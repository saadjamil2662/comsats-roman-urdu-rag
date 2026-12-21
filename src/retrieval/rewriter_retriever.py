"""Inference with the trained local LoRA adapter."""

import torch

from src.retrieval.base_retriever import Hit, Retriever
from src.retrieval.dense_retriever import Dense


def prompt(query: str) -> str:
    return f"Rewrite Roman Urdu as an English search query: {query}\nEnglish: "


class Rewrite(Retriever):
    def __init__(self, c):
        self.dense = Dense(c)
        self.mock = c.smoke_test and not (c.models / "rewriter_lora").exists()
        if not self.mock:
            from peft import AutoPeftModelForCausalLM, AutoPeftModelForSeq2SeqLM
            from transformers import AutoTokenizer

            path = str(c.models / "rewriter_lora")
            self.tok = AutoTokenizer.from_pretrained(path)
            self.causal = not c.smoke_test and "qwen" in c.rewriter.lower()
            cls = AutoPeftModelForCausalLM if self.causal else AutoPeftModelForSeq2SeqLM
            self.model = cls.from_pretrained(path).eval()
            if torch.cuda.is_available():
                self.model.cuda()
                if self.causal:
                    self.model.half()

    @torch.inference_mode()
    def search(self, query: str, k: int) -> list[Hit]:
        if not self.mock:
            x = self.tok(
                prompt(query), return_tensors="pt", truncation=True, max_length=128
            ).to(self.model.device)
            x.pop("token_type_ids", None)
            y = self.model.generate(**x, max_new_tokens=64, do_sample=False)
            start = x.input_ids.size(1) if self.causal else 0
            query = self.tok.decode(y[0, start:], skip_special_tokens=True)
        return self.dense.search(query, k)
