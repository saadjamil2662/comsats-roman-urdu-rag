"""Create print and vector versions of the comparison figures."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.config import config


def plot(c) -> None:
    with (c.results / "results.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["subset"] == "overall"]
    x = np.arange(len(rows))
    names = [r["pipeline"] for r in rows]
    colors = ["#16496b", "#008977", "#db7941"]
    for title, keys in [
        ("Retrieval accuracy", ["Recall@1", "Recall@5", "MRR"]),
        ("Clean minus noisy", ["Recall@5_drop", "MRR_drop"]),
        ("Retrieval speed and accuracy", []),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        ax.set_title(("Mock · " if c.mock else "") + title, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        if keys:
            for j, key in enumerate(keys):
                ax.bar(
                    x + (j - (len(keys) - 1) / 2) * 0.25,
                    [float(r[key]) for r in rows],
                    width=0.24,
                    label=key.replace("_drop", ""),
                    color=colors[j],
                )
            ax.set_xticks(x, names)
            ax.set_ylabel("Score" if len(keys) == 3 else "Difference in score")
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        else:
            for i, r in enumerate(rows):
                ax.scatter(
                    float(r["mean_ms"]), float(r["Recall@5"]), s=60, label=names[i]
                )
            ax.set(xlabel="Mean retrieval time (ms)", ylabel="Recall@5")
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(
                c.results / (title.lower().replace(" ", "_") + "." + ext), dpi=300
            )
        plt.close(fig)


if __name__ == "__main__":
    plot(config())
