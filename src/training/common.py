"""Shared validation holdout, checkpoint resume and tiny offline models."""

from pathlib import Path

import torch
from datasets import Dataset
from transformers import Trainer
from transformers.trainer_utils import get_last_checkpoint

from src.data_gen.check_leakage import check
from src.utils.config import read


def tiny(c, kind: str) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertModel,
        PreTrainedTokenizerFast,
        T5Config,
        T5ForConditionalGeneration,
    )

    torch.set_num_threads(2)
    path = c.models / ("tiny-" + kind)
    vocab = [
        "[PAD]",
        "[UNK]",
        "[EOS]",
        "policy",
        "rule",
        "ka",
        "btao",
        "What",
        "is",
        "the",
        "query",
        "passage",
    ]
    vocab += [r["text"].split()[0] for r in read(c.chunks)]
    backend = Tokenizer(
        models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
        model_max_length=128,
    )
    tok.model_input_names = ["input_ids", "attention_mask"]
    tok.save_pretrained(path)
    if kind == "rewriter":
        model = T5ForConditionalGeneration(
            T5Config(
                vocab_size=len(vocab),
                d_model=16,
                d_kv=8,
                d_ff=32,
                num_layers=1,
                num_heads=2,
                decoder_start_token_id=0,
                eos_token_id=2,
            )
        )
    else:
        cls = BertModel if kind == "embedder" else BertForSequenceClassification
        model = cls(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                num_labels=1,
            )
        )
    model.save_pretrained(path)
    return str(path)


def setup(c, kind: str) -> tuple[str, dict, dict]:
    check(c, kind == "reranker")
    rows = read(c.labels if kind == "reranker" else c.pairs)
    # Keep all positive/negative examples of a query together.
    import random

    queries = sorted({r["query_roman_urdu"] for r in rows})
    if len(queries) < 4:
        raise ValueError("Need at least four distinct training questions")
    random.Random(c.seed).shuffle(queries)
    held = set(queries[: max(2, len(queries) // 10)])
    if getattr(c, "reserve_calibration", False):
        calibration = set(queries[:600])
        rows = [r for r in rows if r["query_roman_urdu"] not in calibration]
    split = {
        name: Dataset.from_list(
            [r for r in rows if (r["query_roman_urdu"] in held) == valid]
        )
        for name, valid in (("train_dataset", False), ("eval_dataset", True))
    }
    gpu = torch.cuda.is_available() and not c.smoke_test
    bf = gpu and torch.cuda.is_bf16_supported()
    batch = 2 if c.smoke_test or kind == "rewriter" else c.batch_size
    if kind == "rewriter" and not c.smoke_test:
        batch = getattr(c, "rewriter_batch", batch)
    args = {
        "output_dir": str(c.models / (kind + "_checkpoints")),
        "seed": c.seed,
        "data_seed": c.seed,
        "num_train_epochs": 1 if c.smoke_test else c.epochs,
        "use_cpu": c.smoke_test,
        "learning_rate": c.learning_rates[kind],
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": batch,
        "gradient_accumulation_steps": c.accumulation,
        "fp16": gpu and not bf,
        "bf16": bf,
        "report_to": "none",
        "disable_tqdm": getattr(c, "reserve_calibration", False),
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }
    name = (
        tiny(c, kind)
        if c.smoke_test
        else (c.encoder_path if kind == "embedder" else getattr(c, kind))
    )
    return name, split, args


def fit(trainer: Trainer, dest: Path) -> None:
    checkpoint = get_last_checkpoint(trainer.args.output_dir)
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(dest))
    if trainer.processing_class is not None and not (dest / "modules.json").exists():
        trainer.processing_class.save_pretrained(dest)
