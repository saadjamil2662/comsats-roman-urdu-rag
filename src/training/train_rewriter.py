"""LoRA tuning for either encoder-decoder or causal rewriting."""

from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from src.retrieval.rewriter_retriever import prompt
from src.training.common import fit, setup
from src.utils.config import config
from src.utils.seeding import release


def train(c) -> None:
    name, split, args = setup(c, "rewriter")
    causal = "qwen" in name.lower()
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cls = AutoModelForCausalLM if causal else AutoModelForSeq2SeqLM
    base = cls.from_pretrained(name)
    base.config.use_cache = False
    targets = sorted(
        {
            n.split(".")[-1]
            for n, _ in base.named_modules()
            if n.split(".")[-1] in {"q", "v", "q_proj", "v_proj"}
        }
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=c.lora_rank,
            lora_alpha=c.lora_alpha,
            target_modules=targets,
            task_type="CAUSAL_LM" if causal else "SEQ_2_SEQ_LM",
        ),
    )

    def encode(row: dict) -> dict:
        ids = tok(
            prompt(row["query_roman_urdu"]), max_length=128, truncation=True
        ).input_ids
        target = tok(
            row["english_query"],
            add_special_tokens=False,
            max_length=63,
            truncation=True,
        ).input_ids
        target += [tok.eos_token_id]
        if causal:
            return {"input_ids": ids + target, "labels": [-100] * len(ids) + target}
        return {"input_ids": ids, "labels": target}

    for key, ds in split.items():
        split[key] = ds.map(encode, remove_columns=ds.column_names)
    trainer = Trainer(
        model=model,
        processing_class=tok,
        data_collator=DataCollatorForSeq2Seq(tok),
        args=TrainingArguments(
            **args,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            label_names=["labels"],
        ),
        **split,
    )
    fit(trainer, c.models / "rewriter_lora")


if __name__ == "__main__":
    train(config())
    release()
