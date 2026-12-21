"""Contrastive E5 training with unique in-batch passages."""

from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from src.ingestion.build_indexes import build
from src.training.common import fit, setup
from src.utils.config import config
from src.utils.seeding import release


def train(c) -> None:
    name, split, args = setup(c, "embedder")
    model = SentenceTransformer(name)
    model.max_seq_length = c.max_length
    q, p = c.prefixes[c.encoder]
    for key, ds in split.items():
        split[key] = ds.map(
            lambda r: {
                "anchor": q + r["query_roman_urdu"],
                "positive": p + r["positive_text"],
            },
            remove_columns=ds.column_names,
        )
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=MultipleNegativesRankingLoss(model),
        args=SentenceTransformerTrainingArguments(
            **args, batch_sampler=BatchSamplers.NO_DUPLICATES
        ),
        **split,
    )
    fit(trainer, c.models / "embedder_finetuned")


def run(c) -> None:
    train(c)
    release()
    build(c, tuned=True)


if __name__ == "__main__":
    run(config())
