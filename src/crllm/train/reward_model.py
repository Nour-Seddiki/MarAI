"""Stage 3: train the constitutional reward model on the judge-ranked pairs (data/<data.stage3_file>).

Model: model.reward (Stage 1 v2 merged: in the raw base, <think>/</think>/<|im_end|> are
untrained rows that all look the same) as AutoModelForSequenceClassification with ONE output,
LoRA on the backbone plus a fully trained score head (kept in fp32: bf16 rounds away its small
updates). Loss: Bradley-Terry with a margin, -log sigmoid(r_chosen - r_rejected - m), with
m = rm.margin_scale * rank_gap, so pairs the judge separated widely must be separated more.

Prompts are split train / held-out (data.rm_holdout_frac) by prompt, never by pair. The gate is
held-out pairwise accuracy >= rm.min_accuracy, reported overall, per source and per rank gap.

Outputs: ckpt_dir/rm-adapter (LoRA + head) and ckpt_dir/rm (merged, bf16) for Stage 4.

    python -m crllm.train.reward_model --config debug_v2
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

from crllm.config import add_config_args, config_from_args, write_run_json
from crllm.runtime import apply_runtime

log = logging.getLogger("crllm.reward_model")


def split_by_prompt(rows: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    keys = sorted({r["key"] for r in rows})
    random.Random(seed).shuffle(keys)
    n_hold = max(1, round(frac * len(keys))) if frac > 0 and len(keys) > 1 else 0
    held = set(keys[:n_hold])
    return [r for r in rows if r["key"] not in held], [r for r in rows if r["key"] in held]


def pair_report(rows: list[dict], chosen: list[float], rejected: list[float]) -> dict:
    """Pairwise accuracy overall / by source / by rank gap, and how often a malformed turn loses."""
    groups: dict[str, list[bool]] = defaultdict(list)
    for r, c, rj in zip(rows, chosen, rejected):
        win = c > rj
        groups["all"].append(win)
        groups[f"source:{r['source']}"].append(win)
        groups[f"gap:{r['rank_gap']:g}"].append(win)
        if r.get("chosen_well_formed") and not r.get("rejected_well_formed"):
            groups["well_formed_beats_malformed"].append(win)
    rep = {k: {"acc": round(sum(v) / len(v), 3), "n": len(v)} for k, v in sorted(groups.items())}
    rep["mean_margin"] = round(sum(c - rj for c, rj in zip(chosen, rejected)) / max(1, len(rows)), 3)
    return rep


def main(argv: list[str] | None = None) -> Path:
    ap = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke runs)")
    ap.add_argument("--data", default=None, help="prefs jsonl (default data_dir/data.stage3_file)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = config_from_args(args)
    applied = apply_runtime(cfg.runtime)

    import torch
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from trl import RewardConfig, RewardTrainer

    from crllm.format import IM_END
    from crllm.modeling import _dtype, lora_config
    from crllm.rm import rm_input_ids, score_ids

    rm = cfg.rm
    data_path = Path(args.data) if args.data else cfg.path("data_dir") / cfg.data.stage3_file
    rows = [json.loads(line) for line in data_path.open(encoding="utf-8")]
    train_rows, held_rows = split_by_prompt(rows, cfg.data.rm_holdout_frac, cfg.seed)
    base = cfg.model.reward
    out_dir, merged_dir = cfg.path("ckpt_dir") / "rm-adapter", cfg.path("ckpt_dir") / "rm"
    log.info("%d pairs (%d prompts): %d train / %d held-out pairs; base %s", len(rows),
             len({r["key"] for r in rows}), len(train_rows), len(held_rows), base)

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None or tok.pad_token == IM_END:
        raise SystemExit(f"pad token {tok.pad_token!r} must exist and differ from {IM_END} (the scored last token)")

    def encode(rs):
        return Dataset.from_list([{
            "chosen_ids": rm_input_ids(tok, r["prompt"], r["chosen"], rm.max_length),
            "rejected_ids": rm_input_ids(tok, r["prompt"], r["rejected"], rm.max_length),
            "margin": rm.margin_scale * float(r["rank_gap"]),
        } for r in rs])

    train_ds, held_ds = encode(train_rows), encode(held_rows) if held_rows else None

    torch.manual_seed(cfg.seed)  # the score head starts random
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=1, dtype=_dtype(cfg.model.dtype), attn_implementation=cfg.model.attn_implementation,
        device_map={"": 0} if torch.cuda.is_available() else None)
    model.config.pad_token_id = tok.pad_token_id

    steps_per_epoch = max(1, len(train_rows) // (rm.batch_size * rm.grad_accum))
    eval_every = max(10, steps_per_epoch // 2)
    rcfg = RewardConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=rm.batch_size,
        per_device_eval_batch_size=rm.batch_size,
        gradient_accumulation_steps=rm.grad_accum,
        learning_rate=rm.lr,
        num_train_epochs=rm.epochs,
        max_steps=args.max_steps,
        warmup_steps=0.05,  # transformers 5: a float in [0, 1) is a ratio of total steps
        lr_scheduler_type="cosine",
        optim="adamw_torch",  # only LoRA + head train: a full-precision optimizer state is small
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),  # CPU smoke runs (CUDA_VISIBLE_DEVICES=-1)
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg.train.logging_steps,
        eval_strategy="steps" if held_ds is not None else "no",
        eval_steps=eval_every,
        save_steps=eval_every,
        save_total_limit=2,
        report_to=cfg.tracking.report_to,
        run_name=f"{cfg.tracking.project}-rm-{cfg.name}",
        seed=cfg.seed,
        max_length=rm.max_length,
        center_rewards_coefficient=0.01,  # keeps scores near 0, so the GRPO reward's sigmoid isn't saturated
        dataloader_num_workers=0,
    )
    trainer = RewardTrainer(model=model, args=rcfg, processing_class=tok, train_dataset=train_ds,
                            eval_dataset=held_ds, peft_config=lora_config(cfg.lora, task_type="SEQ_CLS"))
    # the head is a full trained module copy: keep it in fp32, and feed it fp32 hidden states
    # (under CUDA autocast the matmul runs in bf16 anyway; without autocast the dtypes must match)
    for name, mod in trainer.model.named_modules():
        if "score" in name and isinstance(mod, torch.nn.Linear) and mod.weight.requires_grad:
            mod.float()
            mod.register_forward_pre_hook(lambda m, a: (a[0].to(m.weight.dtype), *a[1:]))
    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    log.info("trainable parameters: %.1fM; %d steps per epoch", n_train / 1e6, steps_per_epoch)

    def held_out_report(m) -> dict | None:
        if not held_rows:
            return None
        c = score_ids(m, list(held_ds["chosen_ids"]), tok.pad_token_id, rm.batch_size * 2)
        rj = score_ids(m, list(held_ds["rejected_ids"]), tok.pad_token_id, rm.batch_size * 2)
        return pair_report(held_rows, c, rj)

    before = held_out_report(trainer.model)  # random head: should be near 0.5
    log.info("held-out before training: %s", before and before["all"])
    trainer.train()
    after = held_out_report(trainer.model)
    log.info("held-out after training: %s", json.dumps(after, indent=1))

    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    merged = trainer.model.merge_and_unload().to(torch.bfloat16)
    merged.config.pad_token_id = tok.pad_token_id
    merged.save_pretrained(str(merged_dir))
    tok.save_pretrained(str(merged_dir))

    acc = after["all"]["acc"] if after else None
    passed = acc is not None and acc >= rm.min_accuracy
    meta = dict(base=base, data=str(data_path), n_train_pairs=len(train_rows), n_held_pairs=len(held_rows),
                held_out_before=before, held_out=after, gate={"min_accuracy": rm.min_accuracy, "passed": passed},
                runtime=applied, peak_gpu_gib=torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else None)
    write_run_json(out_dir, cfg, **meta)
    write_run_json(merged_dir, cfg, **meta)
    log.info("saved %s and %s; held-out accuracy %s (gate %.2f: %s)", out_dir, merged_dir, acc, rm.min_accuracy,
             "PASSED" if passed else "FAILED")
    return merged_dir


if __name__ == "__main__":
    main()
