"""Binary cross-encoder training with a single relevance logit."""

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.training.common import fit, setup
from src.utils.config import config
from src.utils.seeding import release


class BinaryTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            out.logits.flatten().float(), labels.float()
        )
        return (loss, out) if return_outputs else loss


def train(c) -> None:
    name, split, args = setup(c, "reranker")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=1, ignore_mismatched_sizes=True
    )

    def encode(batch: dict) -> dict:
        return dict(
            tok(
                batch["query_roman_urdu"],
                batch["chunk_text"],
                truncation=True,
                max_length=c.max_length,
            ),
            labels=batch["label"],
        )

    for key, ds in split.items():
        split[key] = ds.map(encode, batched=True, remove_columns=ds.column_names)
    trainer = BinaryTrainer(
        model=model, args=TrainingArguments(**args), processing_class=tok, **split
    )
    fit(trainer, c.models / "reranker_finetuned")


if __name__ == "__main__":
    train(config())
    release()
