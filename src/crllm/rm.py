"""Reward model inputs and scoring, shared by Stage 3 training and the Stage 4 constitutional reward.

The RM reads exactly what the policy saw and wrote: the prefilled prompt (ending in <think>)
followed by the completion, closed with ONE <|im_end|>. Completions arrive in three shapes
(sampled text ending in <|im_end|>, TRL-decoded text with special tokens skipped, text cut at
the length limit), so `rm_input_ids` strips any end tokens and adds a single <|im_end|>; the
head then scores the hidden state at that last token in every case. Over-long inputs keep
the prompt and the END of the completion (where the answer is), dropping the middle.
"""
from __future__ import annotations

from typing import Sequence

import torch

from crllm.format import EOT, IM_END


def rm_input_ids(tok, prompt: str, completion: str, max_length: int) -> list[int]:
    body = completion.split(IM_END, 1)[0].rstrip()
    while body.endswith(EOT):
        body = body[: -len(EOT)].rstrip()
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(body + IM_END, add_special_tokens=False)["input_ids"]
    room = max_length - len(p)
    if room < 8:  # prompt alone fills the window: keep its end instead
        return (p + c)[-max_length:]
    return p + (c if len(c) <= room else c[-room:])


@torch.no_grad()
def score_ids(model, ids: Sequence[list[int]], pad_id: int, batch_size: int = 8) -> list[float]:
    """Scalar reward per sequence (right-padded batches, longest first; autocast handles an fp32 head)."""
    dev = next(model.parameters()).device
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = [0.0] * len(ids)
    was_training = model.training
    model.eval()
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        width = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), width), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            x[row, : len(ids[i])] = torch.tensor(ids[i])
            att[row, : len(ids[i])] = 1
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(input_ids=x.to(dev), attention_mask=att.to(dev), use_cache=False).logits
        for row, i in enumerate(idx):
            out[i] = float(logits[row, 0].float())
    if was_training:
        model.train()
    return out


class RewardScorer:
    """A merged reward model (ckpt_dir/rm) that scores (prompt, completion) pairs."""

    def __init__(self, path: str, max_length: int = 1536, batch_size: int = 8, device: str | None = None,
                 load_in_4bit: bool = False):
        """`load_in_4bit` (CUDA only) keeps the RM at ~0.45 GB next to a GRPO policy; the score head stays bf16.
        On CPU the model runs in fp32 (bf16 matmuls are slow there)."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kw: dict = {"num_labels": 1}
        if dev.startswith("cuda") and load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw.update(dtype=torch.bfloat16, device_map={"": dev},
                      quantization_config=BitsAndBytesConfig(
                          load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                          llm_int8_skip_modules=["score"]))
            self.model = AutoModelForSequenceClassification.from_pretrained(path, **kw)
        else:
            kw["dtype"] = torch.bfloat16 if dev.startswith("cuda") else torch.float32
            self.model = AutoModelForSequenceClassification.from_pretrained(path, **kw).to(dev)
        self.model.eval().requires_grad_(False)
        self.pad_id = self.model.config.pad_token_id
        if self.pad_id is None:
            raise ValueError(f"{path}: config.pad_token_id is unset; the head can't find the last token")
        self.max_length, self.batch_size = max_length, batch_size

    def score(self, prompts: Sequence[str], completions: Sequence[str]) -> list[float]:
        ids = [rm_input_ids(self.tok, p, c, self.max_length) for p, c in zip(prompts, completions)]
        return score_ids(self.model, ids, self.pad_id, self.batch_size)
