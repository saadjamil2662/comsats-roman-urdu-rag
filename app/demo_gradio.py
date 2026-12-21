"""Local two-column comparison with sequential model loading."""

import gradio as gr

from src.evaluation.run_benchmark import PIPELINES
from src.rag.generator import answer, context
from src.utils.config import config
from src.utils.seeding import release


def demo(c) -> gr.Blocks:
    pipelines = PIPELINES.copy()
    expanded = (c.data / "E.json").exists() and (c.data / "noise_encoder").is_dir()
    if expanded:
        from src.retrieval.adaptive import Adaptive, NoiseDense

        pipelines.update(D=NoiseDense, E=Adaptive)

    def single(query: str, name: str) -> tuple[str, str]:
        model = pipelines[name](c)
        hits, ms = model.retrieve(query, c.top_k)
        return (
            f"{name} · {ms:.1f} ms\n\n" + answer(c, query, hits[: c.context_k]),
            context(hits[:5]),
        )

    def compare(query: str, left: str, right: str) -> list[str]:
        if not query.strip():
            raise gr.Error("Enter a Roman Urdu question")
        output = []
        for name in (left, right):
            try:
                output.extend(single(query, name))
            except (FileNotFoundError, OSError) as exc:
                output.extend([f"Check index and model files for {name}", str(exc)])
            finally:
                release()
        return output

    with gr.Blocks(title="Bridging the Script Gap") as ui:
        gr.Markdown(
            "# Bridging the Script Gap\nCOMSATS Islamabad · "
            + (
                "Admissions and academic policies"
                if expanded
                else "Undergraduate admissions guide, 2024–25"
            )
        )
        if c.mock:
            gr.Markdown("**Mock run** · Answers show evidence only.")
        gr.Markdown(
            "base-A · Dense &nbsp; base-B · Translation &nbsp; base-C · HyDE  \n"
            "A · Tuned E5 &nbsp; B · Local rewrite &nbsp; C · Rerank &nbsp; A+C · Both"
        )
        if expanded:
            gr.Markdown("D · Noise-trained E5 &nbsp; E · Adaptive rank fusion")
        q = gr.Textbox(
            label="Roman Urdu question",
            placeholder="Islamabad campus mein kon se programs offer hotay hain?",
        )
        run = gr.Button("Compare", variant="primary")
        inputs, outputs = [q], []
        with gr.Row():
            for default in ("D", "E") if expanded else ("base-A", "base-B"):
                with gr.Column():
                    inputs.append(
                        gr.Dropdown(list(pipelines), value=default, label="Pipeline")
                    )
                    outputs.extend(
                        [
                            gr.Textbox(label="Answer and retrieval time", lines=6),
                            gr.Textbox(label="Top five passages", lines=12),
                        ]
                    )
        run.click(compare, inputs, outputs, concurrency_limit=1)
    return ui


if __name__ == "__main__":
    demo(config()).launch(server_name="127.0.0.1", share=False)
