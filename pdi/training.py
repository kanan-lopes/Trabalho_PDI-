"""Treino supervisionado e escolha do checkpoint pela perda de validação."""
import os
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import path, signature
from .data import LABELS, load_manifest
from .images import load_image
from .models import build_resnet, cnn_transform, configure_torch


def training_identity(rows):
    return signature(sorted((row["image_id"], row["label"], row["generator"], row["split"])
                            for row in rows if row["split"] != "test"))


class Images(Dataset):
    def __init__(self, rows, root, transform):
        self.rows = rows
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.transform(load_image(self.root / row["path"])), LABELS[row["label"]]


def run_epoch(model, loader, device, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = 0
    correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(images)
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Perda não finita no treinamento/validação.")
        loss_sum += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return loss_sum / len(loader.dataset), correct / len(loader.dataset)


def publish_checkpoint(state, checkpoint):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=checkpoint.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            torch.save(state, stream)
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def train(config):
    rows = load_manifest(config)
    settings = config["cnn"]
    if settings["batch_size"] < 2 or settings["epochs"] < 1 or settings["image_size"] < 32:
        raise ValueError("Use batch_size >= 2, epochs >= 1 e image_size >= 32.")
    device = configure_torch(config)
    transform = cnn_transform(settings["image_size"])
    root = path(config["data"]["root"])
    loaders = {}
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        if {row["label"] for row in selected} != set(LABELS):
            raise ValueError(f"Split {split} precisa conter as duas classes.")
        is_train = split == "train"
        # Evita batch unitário em camadas de normalização para resoluções pequenas.
        drop_last = is_train and len(selected) > settings["batch_size"] and (
            len(selected) % settings["batch_size"] == 1)
        loaders[split] = DataLoader(Images(selected, root, transform), shuffle=is_train,
                                    batch_size=settings["batch_size"], num_workers=0,
                                    drop_last=drop_last)
    model = build_resnet(settings["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    loss_fn = nn.CrossEntropyLoss()
    training = dict(generator=config["data"]["train_generator"], identity=training_identity(rows),
                    seed=config["seed"], device=str(device), torch=str(torch.__version__),
                    initialization="IMAGENET1K_V1" if settings["pretrained"] else "random",
                    settings=dict(settings), history=[])
    best_loss = float("inf")
    best_weights = None
    best_epoch = None
    for epoch in range(1, settings["epochs"] + 1):
        loss, accuracy = run_epoch(model, loaders["train"], device, loss_fn, optimizer)
        val_loss, val_accuracy = run_epoch(model, loaders["validation"], device, loss_fn)
        training["history"].append(dict(epoch=epoch, loss=loss, accuracy=accuracy,
                                        val_loss=val_loss, val_accuracy=val_accuracy))
        print(f"época {epoch}: train_loss={loss:.4f}, val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    training["best_epoch"] = best_epoch
    checkpoint = path(settings["checkpoint"])
    publish_checkpoint(dict(weights=best_weights, labels=LABELS, mode=config["mode"],
                            image_size=settings["image_size"], training=training), checkpoint)
    return checkpoint
