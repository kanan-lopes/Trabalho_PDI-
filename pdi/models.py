"""Detectores e medições comuns de inferência."""
import json
import random
import re
try:
    import resource
except ImportError:
    resource = None
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from .config import path, sha256, signature
from .data import LABELS

PROMPT = (
    "You are analyzing an image for a digital image forensics experiment. "
    "Classify whether the image is a real photograph or an AI-generated image. "
    "Answer with exactly one label: REAL or FAKE."
)
EXPLANATION = (
    "Describe visible clues relevant to whether this image is an actual photograph "
    "or AI-generated. State uncertainty and avoid asserting provenance as fact."
)


def configure_torch(config):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível. Use device: cpu ou auto.")
    return torch.device(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class Prediction:
    prediction: str | None
    raw_response: str | None
    fake_score: float | None
    preprocess_s: float
    inference_s: float
    score_s: float | None
    peak_vram_mib: float | None
    process_peak_rss_mib: float
    score_error: str | None = None


def parse_response(response):
    match = re.fullmatch(r"\s*(REAL|FAKE)[.!]?\s*", response, re.IGNORECASE)
    return match[1].upper() if match else None


class Detector:
    def __init__(self, device):
        self.device = device

    @torch.inference_mode()
    def predict(self, image):
        sync(self.device)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        inputs = self.preprocess(image)
        sync(self.device)
        prepared = perf_counter()
        label, response, score = self.classify(inputs)
        sync(self.device)
        classified = perf_counter()
        score_time = None
        score_error = None
        if self.separate_score:
            try:
                score = self.score(inputs)
                sync(self.device)
                if score is None:
                    score_error = "A continuação canônica não pôde ser pontuada."
            except (RuntimeError, ValueError, MemoryError) as exc:
                score_error = f"{type(exc).__name__}: {exc}"
            if score_error and cuda:
                torch.cuda.empty_cache()
            score_time = perf_counter() - classified
        peak = torch.cuda.max_memory_allocated(
            self.device) / 2**20 if cuda else None
        # Linux registra ru_maxrss em KiB; a medida inclui o processo desde seu início.
        rss = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
               if resource is not None else None
               )
        return Prediction(label, response, score, prepared - start, classified - prepared,
                          score_time, peak, rss, score_error)


def cnn_transform(size):
    return transforms.Compose([
        transforms.Resize(round(size * 256 / 224), antialias=True),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])


def build_resnet(pretrained=False):
    model = resnet18(weights=None)
    if pretrained:
        weights = ResNet18_Weights.IMAGENET1K_V1
        state = torch.hub.load_state_dict_from_url(
            weights.url, model_dir=str(path(".cache/torch")), check_hash=True, weights_only=True)
        model.load_state_dict(state)
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    return model


class CNNDetector(Detector):
    separate_score = False

    def __init__(self, config, device):
        super().__init__(device)
        checkpoint = path(config["cnn"]["checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint ausente: {checkpoint}. Execute train_cnn.py.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["labels"] != LABELS or state["mode"] != config["mode"]:
            raise ValueError(
                "Checkpoint incompatível com os rótulos ou modo configurado.")
        self.training = state["training"]
        self.revision = sha256(checkpoint)
        self.size = state["image_size"]
        if self.size != config["cnn"]["image_size"]:
            raise ValueError(
                "Tamanho de entrada da CNN diverge do checkpoint.")
        self.transform = cnn_transform(self.size)
        self.model = build_resnet()
        self.model.load_state_dict(state["weights"])
        self.model.to(device).eval()

    def preprocess(self, image):
        return self.transform(image).unsqueeze(0).to(self.device)

    def classify(self, inputs):
        scores = self.model(inputs).softmax(dim=-1)[0]
        if not torch.isfinite(scores).all():
            raise RuntimeError("A CNN retornou escores não finitos.")
        label = "FAKE" if scores.argmax().item() == LABELS["FAKE"] else "REAL"
        return label, None, scores[LABELS["FAKE"]].item()


def sequence_logprob(logits, tokens):
    """Soma log p(token | imagem, prompt e tokens anteriores) de uma continuação."""
    return logits.float().log_softmax(-1).gather(-1, tokens[..., None]).sum()


class VLMDetector(Detector):
    def __init__(self, config, device):
        super().__init__(device)
        from huggingface_hub import snapshot_download
        from transformers import (
            AutoProcessor,
            Idefics3ForConditionalGeneration,
            Qwen2_5_VLForConditionalGeneration,
        )

        settings = config["vlm"]
        reference = settings["model"]
        self.name = reference
        local = path(reference)
        if local.is_dir():
            folder = local
            # Vincula a retomada ao conteúdo efetivo dos pesos e do processor.
            files = sorted(file for file in folder.rglob("*")
                           if file.is_file() and ".git" not in file.relative_to(folder).parts)
            self.revision = signature(
                [(str(f.relative_to(folder)), sha256(f)) for f in files])
        else:
            folder = Path(snapshot_download(
                reference, revision=settings["revision"], local_files_only=settings["local_only"],
                cache_dir=path(".cache/huggingface"),
                allow_patterns=["*.json", "*.safetensors",
                                "*.txt", "*.model", "*.jinja"],
            ))
            self.revision = folder.name
        architecture = json.loads(
            (folder / "config.json").read_text())["model_type"]
        if architecture == "qwen2_5_vl":
            model_class = Qwen2_5_VLForConditionalGeneration
            # Limites do processor oficial do Qwen, com resolução adaptativa.
            processor_options = {"min_pixels": 4 * 28 **
                                 2, "max_pixels": settings["max_pixels"]}
        elif architecture == "idefics3":
            model_class = Idefics3ForConditionalGeneration
            processor_options = {"do_image_splitting": False}
        elif architecture == "smolvlm":
            from transformers import SmolVLMForConditionalGeneration

            model_class = SmolVLMForConditionalGeneration
            processor_options = {"do_image_splitting": False}
        else:
            raise ValueError(
                f"Arquitetura de VLM sem adaptador: {architecture}")
        self.processor = AutoProcessor.from_pretrained(
            folder, **processor_options)
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                 else torch.float16) if device.type == "cuda" else torch.float32
        self.model = model_class.from_pretrained(
            folder, dtype=dtype, use_safetensors=True)
        self.model.to(device).eval()
        self.max_new_tokens = settings["max_new_tokens"]
        self.separate_score = settings["scores"]
        self.model_dtype = dtype
        self.architecture = architecture

    def preprocess(self, image, prompt=PROMPT):
        messages = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[text], images=[image], return_tensors="pt",
                               add_special_tokens=False).to(self.device)
        batch["pixel_values"] = batch["pixel_values"].to(self.model_dtype)
        return batch

    def generate(self, inputs, max_tokens):
        output = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=max_tokens)
        generated = output[:, inputs["input_ids"].shape[-1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]

    def classify(self, inputs):
        response = self.generate(inputs, self.max_new_tokens)
        return parse_response(response), response, None

    def score(self, inputs):
        from torch.nn.functional import pad

        logprobs = []
        for label in LABELS:
            token_ids = self.processor.tokenizer(
                label, add_special_tokens=False).input_ids
            if not token_ids or self.processor.tokenizer.decode(token_ids) != label:
                return None
            tokens = torch.tensor([token_ids], device=self.device)
            extra = len(token_ids)
            extended = dict(inputs)
            extended["input_ids"] = torch.cat(
                (inputs["input_ids"], tokens), dim=1)
            extended["attention_mask"] = pad(
                inputs["attention_mask"], (0, extra), value=1)
            logits = self.model(**extended, use_cache=False,
                                logits_to_keep=extra + 1).logits
            logprobs.append(sequence_logprob(logits[:, :-1], tokens))
        scores = torch.stack(logprobs).softmax(dim=0)
        return scores[LABELS["FAKE"]].item() if torch.isfinite(scores).all() else None

    @torch.inference_mode()
    def explain(self, image):
        return self.generate(self.preprocess(image, EXPLANATION), 100)


DETECTORS = {"cnn": CNNDetector, "vlm": VLMDetector}
