"""Interface local para demonstrar a classificação e as degradações."""
from time import perf_counter

import gradio as gr
import torch

from pdi.config import load_config, parser
from pdi.images import degrade, load_image
from pdi.models import DETECTORS, configure_torch, sync


def build_app(config):
    device = configure_torch(config)
    models = {}
    settings = config["evaluation"]["degradation"]
    initial_jpeg = settings["jpeg"][0]
    initial_blur = settings["blur"][0]

    def detector(name):
        if name not in models:
            started = perf_counter()
            instance = DETECTORS[name](config, device)
            sync(device)
            models[name] = instance, perf_counter() - started
        return models[name]

    def process(upload, kind, quality, radius):
        if upload is None:
            raise gr.Error("Carregue uma imagem JPG ou PNG.")
        try:
            image = load_image(upload)
        except (OSError, ValueError) as exc:
            raise gr.Error(f"Imagem inválida: {exc}") from exc
        value = int(quality) if kind == "jpeg" else radius
        return image, degrade(image, kind, value)

    def classify(upload, model, kind, quality, radius):
        original, image = process(upload, kind, quality, radius)
        rows = []
        for name in ("cnn", "vlm") if model == "ambos" else (model,):
            try:
                instance, load_s = detector(name)
                pred = instance.predict(image)
                rows.append([name.upper(), pred.prediction or "Resposta inválida", pred.fake_score,
                             round(pred.inference_s * 1000, 2), round(pred.preprocess_s * 1000, 2),
                             round(load_s, 2), "\n".join(filter(None, (
                                 pred.raw_response, pred.score_error)))])
            except Exception as exc:
                rows.append([name.upper(), "Erro", None, None, None, None,
                             f"{type(exc).__name__}: {exc}"])
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        return original, image, rows

    def explain(upload, kind, quality, radius):
        _, image = process(upload, kind, quality, radius)
        try:
            instance, _ = detector("vlm")
            return instance.explain(image)
        except Exception as exc:
            raise gr.Error(f"VLM indisponível: {type(exc).__name__}: {exc}") from exc

    def preview(upload, kind, quality, radius):
        return process(upload, kind, quality, radius) if upload else (None, None)

    with gr.Blocks(title="Forense de imagens | UFOP", analytics_enabled=False) as demo:
        gr.Markdown("# Forense de imagens")
        if config["mode"] == "smoke":
            gr.Markdown("**Modo smoke.** A CNN foi treinada com figuras artificiais de desenvolvimento.")
        with gr.Row():
            upload = gr.File(label="Carregar imagem JPG ou PNG", file_types=[".jpg", ".jpeg", ".png"])
            original = gr.Image(label="Original", interactive=False)
            output = gr.Image(label="Processada", interactive=False)
        with gr.Row():
            model = gr.Dropdown(["cnn", "vlm", "ambos"], label="Detector",
                                value="cnn" if config["mode"] == "smoke" else "ambos")
            kind = gr.Dropdown(["original", "jpeg", "blur"], value="original", label="Degradação")
            quality = gr.Slider(1, 100, value=initial_jpeg, step=1, label="Qualidade JPEG",
                                visible=False)
            radius = gr.Slider(0.1, 12, value=initial_blur, step=0.1,
                               label="Raio gaussiano (px)", visible=False)
        controls = [upload, kind, quality, radius]
        kind.change(lambda name: (gr.update(visible=name == "jpeg"), gr.update(visible=name == "blur")),
                    kind, [quality, radius])
        for control in controls:
            control.change(preview, controls, [original, output], concurrency_id="inference")
        button = gr.Button("Classificar", variant="primary")
        results = gr.Dataframe(
            headers=["Modelo", "Classe", "Escore FAKE", "Inferência (ms)",
                     "Pré-processamento (ms)", "Carga inicial (s)", "Resposta bruta ou erro"],
            datatype=["str", "str", "number", "number", "number", "number", "str"],
            interactive=False)
        button.click(classify, [upload, model, kind, quality, radius],
                     [original, output, results], concurrency_id="inference", api_name="classify")
        gr.Markdown("A justificativa é uma interpretação do VLM. Pode conter erros ou alucinações "
                    "e não constitui evidência forense.")
        explain_button = gr.Button("Solicitar interpretação do VLM")
        explanation = gr.Textbox(label="Interpretação gerada", interactive=False)
        explain_button.click(explain, controls, explanation, concurrency_id="inference")
    return demo


if __name__ == "__main__":
    cli = parser("Demonstração local de forense de imagens")
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--port", type=int)
    args = cli.parse_args()
    config = load_config(args)
    build_app(config).queue().launch(server_name=args.host,
                                     server_port=args.port or config["demo"]["port"],
                                     share=False)
