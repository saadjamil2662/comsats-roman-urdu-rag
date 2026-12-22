"""Local two-column comparison with sequential model loading."""

import os

import gradio as gr

from src.evaluation.run_benchmark import PIPELINES
from src.rag.generator import answer, context
from src.utils.config import config, read
from src.utils.seeding import release


def demo(c) -> gr.Blocks:
    pipelines = PIPELINES.copy()
    expanded = (c.data / "E.json").exists() and (c.data / "noise_encoder").is_dir()
    offline = not c.mock and not all(
        os.getenv(key) for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
    )
    saved = {}
    if offline and expanded:
        passages = {r["chunk_id"]: r["text"] for r in read(c.chunks)}
        for name in pipelines:
            path = c.results / "run" / (name + ".jsonl")
            if path.exists():
                for row in read(path):
                    saved.setdefault(row["query_roman_urdu"], {})[name] = row

    def single(query: str, name: str) -> tuple[str, str]:
        if offline:
            row = saved.get(query.strip(), {}).get(name)
            if row:
                evidence = "\n\n".join(
                    f"[{key}] {passages[key]}" for key in row["retrieved_ids"][:5]
                )
                return (
                    f"Recorded · {row['latency_ms']:.1f} ms · Target rank {row['rank'] or 'outside 15'}\n\n"
                    + row["answer"].replace("**", ""),
                    evidence,
                )
        model = pipelines[name](c)
        hits, ms = model.retrieve(query, c.top_k)
        if offline:
            return (
                f"Live local search · {ms:.1f} ms\n\nTop passage\n{context(hits[:1])}",
                context(hits[:5]),
            )
        return (
            f"{name} · {ms:.1f} ms\n\n" + answer(c, query, hits[: c.context_k]),
            context(hits[:5]),
        )

    def compare(query: str) -> list[str]:
        if not query.strip():
            raise gr.Error("Enter a Roman Urdu question")
        output = []
        for name in pipelines:
            try:
                output.extend(single(query, name))
            except (FileNotFoundError, OSError) as exc:
                output.extend([f"Check index and model files for {name}", str(exc)])
            finally:
                release()
        return output

    titles = {
        "C": "C · Cross-encoder reranking",
        "D": "D · Noise-adapted retrieval",
        "E": "E · Adaptive fusion",
    }
    with gr.Blocks(title="COMSATS | Roman Urdu retrieval") as ui:
        gr.Markdown(
            "# Roman Urdu policy search\nCompare three retrieval methods on COMSATS Islamabad documents."
        )
        if c.mock:
            gr.Markdown("Mock run. Answers show evidence only.")
        elif offline:
            gr.Markdown(
                "**Local mode.** Choose a saved question to replay the benchmark or type a new one to search local passages. Fresh bilingual answers require a configured language model."
            )
        first = next(
            (q for q in saved if saved[q].get("C", {}).get("query_id") == "H14"),
            next(iter(saved), ""),
        )
        q = (
            gr.Dropdown(
                choices=list(saved),
                value=first,
                allow_custom_value=True,
                label="Roman Urdu question",
            )
            if saved
            else gr.Textbox(
                label="Roman Urdu question",
                placeholder="Migration ki fees kahan jama karwaun?",
            )
        )
        run = gr.Button("Compare all three", variant="primary")
        outputs = []
        with gr.Row():
            for name, title in titles.items():
                with gr.Column(min_width=300):
                    gr.Markdown("### " + title)
                    initial = (
                        single(first, name)
                        if name in saved.get(first, {})
                        else ("", "")
                    )
                    outputs.extend(
                        [
                            gr.Textbox(
                                label="Answer or best match",
                                lines=10,
                                value=initial[0],
                                interactive=False,
                            ),
                            gr.Textbox(
                                label="Top five passages",
                                lines=12,
                                value=initial[1],
                                interactive=False,
                            ),
                        ]
                    )
        run.click(compare, q, outputs, concurrency_limit=1, api_name="compare")
    return ui


if __name__ == "__main__":
    import sys

    if "--config" not in sys.argv and not any(
        a.startswith("--config=") for a in sys.argv
    ):
        sys.argv.extend(["--config", "configs/split.yaml"])
    demo(config()).launch(server_name="127.0.0.1", share=False)
