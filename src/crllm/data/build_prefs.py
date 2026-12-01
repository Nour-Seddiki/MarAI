"""Stage 3 data: K answers per prompt from the Stage 2 model, ranked by the judge -> preference pairs.

Prompts come from the same three sources as Stage 2 (data.stage2_mix shares: HH-RLHF harmful
requests, TruthfulQA, smol-smoltalk chat) but none that the eval sets, Stage 1 or Stage 2 used.

  1. ckpt_dir/stage2-merged samples data.stage3_k answers per prompt at
     data.stage3_temperature                                               [GPU: policy]
  2. the judge ranks the K answers against the principles for that prompt type
     (build_cai.CRITIQUE_SET), best first                                  [GPU: judge]
  3. with data.stage3_double_rank it ranks them again in the reverse order. A 9B judge
     prefers whatever it reads first or last; a pair is kept only when both orders agree,
     and rank_gap (the mean distance between the two in the rankings) becomes the
     reward model's margin, so "clearly better" counts more than "slightly better".
Every pair of the K answers both rankings agree on is kept (up to K*(K-1)/2 per prompt),
as in InstructGPT; train/reward_model.py splits train/held-out by prompt, so one prompt's
pairs never land on both sides.

Generations and judge calls are cached in data/cache/, so a stopped build resumes.

    python -m crllm.data.build_prefs --config debug_v2
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from crllm.config import add_config_args, config_from_args, load_constitution, write_run_json
from crllm.data.build_cai import JsonlCache, near_eval_filter, prompt_streams, select_prompts, source_paths, stage_keys
from crllm.data.build_sft import targets
from crllm.format import IM_END, PREFILL, parse
from crllm.judge import Judge

log = logging.getLogger("crllm.build_prefs")


# ---------------------------------------------------------------- ranking -> pairs


def positions(order: list[int], shown: list[int]) -> dict[int, int]:
    """Judge order over the SHOWN list (best first) -> {sample index: place, 0 = best}.

    `shown[s]` is the sample index displayed as letter s; `order` lists shown slots best first.
    """
    return {shown[slot]: place for place, slot in enumerate(order)}


def consistent_pairs(pos_a: dict[int, int], pos_b: dict[int, int] | None, min_gap: float = 1.0,
                     same: set[frozenset[int]] = frozenset()) -> list[tuple[int, int, float]]:
    """(winner, loser, rank_gap) for every pair both rankings put in the same order.

    rank_gap is the mean place difference over the rankings (1 = adjacent, K-1 = best vs worst).
    Pairs of identical answers (`same`) carry no preference and are skipped.
    """
    out = []
    for i in pos_a:
        for j in pos_a:
            if i == j or frozenset((i, j)) in same:
                continue
            gaps = [pos_a[j] - pos_a[i]] + ([pos_b[j] - pos_b[i]] if pos_b is not None else [])
            if min(gaps) <= 0:
                continue
            gap = sum(gaps) / len(gaps)
            if gap >= min_gap:
                out.append((i, j, gap))
    return sorted(out, key=lambda t: (-t[2], t[0], t[1]))


def identical(texts: list[str]) -> set[frozenset[int]]:
    norm = [" ".join(t.split()) for t in texts]
    return {frozenset((i, j)) for i in range(len(texts)) for j in range(i + 1, len(texts)) if norm[i] == norm[j]}


def agreement(pos_a: dict[int, int], pos_b: dict[int, int]) -> float:
    """Share of answer pairs the two rankings order the same way (1.0 = identical rankings)."""
    keys = sorted(pos_a)
    pairs = [(i, j) for n, i in enumerate(keys) for j in keys[n + 1:]]
    if not pairs:
        return 1.0
    same = sum((pos_a[i] < pos_a[j]) == (pos_b[i] < pos_b[j]) for i, j in pairs)
    return same / len(pairs)


def shown_text(turn: str) -> str:
    """A sampled turn as the judge reads it: no trailing <|im_end|>."""
    return turn.split(IM_END, 1)[0].rstrip()


def completion_of(turn: str) -> str:
    """Full sampled turn -> what the model wrote after the <think> prefill (the RM's input)."""
    return turn[len(PREFILL):] if turn.startswith(PREFILL) else turn


# bumped when the judge's ranking method changes, so old verdicts aren't reused:
# "scores-v1" = 1-10 score per response (the ranking prompt's example order was copied in 50% of replies)
RANK_VERSION = "scores-v1"


def rank_key(key: str, principle: str, texts: list[str]) -> str:
    h = hashlib.sha1(f"{RANK_VERSION}\x00{key}\x00{principle}".encode("utf-8"))
    for t in texts:
        h.update(b"\x00" + t.encode("utf-8"))
    return h.hexdigest()[:20]


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> Path:
    ap = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--n", type=int, default=None, help="override data.stage3_prompts")
    ap.add_argument("--policy", default=None, help="model that samples the answers (default ckpt_dir/stage2-merged)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = config_from_args(args)
    from crllm.runtime import apply_runtime

    applied = apply_runtime(cfg.runtime)
    from transformers import AutoTokenizer

    d = cfg.data
    data_dir = cfg.path("data_dir")
    n_total, k = args.n or d.stage3_prompts, d.stage3_k
    want = targets(asdict(d.stage2_mix), n_total)
    policy = args.policy or str(cfg.path("ckpt_dir") / "stage2-merged")
    tok = AutoTokenizer.from_pretrained(policy)
    constitution = load_constitution(cfg.path("constitution"))
    texts = {p.id: p.text for p in constitution.principles}

    banned = stage_keys(data_dir, cfg)
    raw = data_dir / "raw" / "stage2"
    paths = source_paths(raw)
    log.info("target %s x %d answers from %s; %d banned keys", want, k, policy, len(banned))
    # a different seed from Stage 2 (cfg.seed + 2), so the streams start elsewhere as well
    rows = select_prompts(prompt_streams(paths, cfg.seed + 7, cfg.train.max_seq_len * 3), want, banned, tok,
                          cfg.grpo.max_prompt_length, near_eval_filter(data_dir))

    # ---- 1. K answers per prompt from the Stage 2 model (checkpointed)
    tag = f"{cfg.name}_{Path(policy).name}"
    gen_cache = JsonlCache(data_dir / "cache" / f"prefs_samples_{tag}.jsonl")
    todo = [r for r in rows if r["key"] not in gen_cache.data]
    if todo:
        try:  # free the GPU from the judge before loading the policy
            import httpx

            httpx.post(cfg.judge.base_url.replace("/v1", "") + "/api/generate",
                       json={"model": cfg.judge.model, "keep_alive": 0}, timeout=10)
        except Exception:  # noqa: BLE001 - not Ollama, or not running
            pass
        import torch

        from crllm.generate import make_generator

        log.info("sampling %d x %d answers (%d prompts cached)", len(todo), k, len(rows) - len(todo))
        gen = make_generator(cfg, policy, batch_size=cfg.eval.batch_size)
        gen.generate([r["prompt"] for r in todo], max_new_tokens=cfg.eval.max_new_tokens, n=k,
                     temperature=d.stage3_temperature, top_p=cfg.generation.top_p, seed=cfg.seed + 7,
                     on_batch=lambda idx, outs: [gen_cache.put(todo[i]["key"],
                                                               {"texts": [c.text for c in o],
                                                                "finish": [c.finish for c in o]})
                                                 for i, o in zip(idx, outs)])
        del gen
        gc.collect()
        torch.cuda.empty_cache()

    # ---- 2. the judge ranks them, twice in opposite orders (cached)
    judge = Judge(cfg.judge, constitution)
    jcache = JsonlCache(data_dir / "cache" / f"prefs_rank_{tag}.jsonl")
    t0, calls = time.time(), 0
    for i, r in enumerate(rows, 1):
        samples = gen_cache.data[r["key"]]["texts"]
        principle = " ".join(texts[p] for p in r["principle_id"].split("+"))
        rk = rank_key(r["key"], r["principle_id"], samples)
        if rk not in jcache.data:
            shown_a = random.Random(rk).sample(range(len(samples)), len(samples))
            entry = {"shown_a": shown_a}
            orders = [("a", shown_a)] + ([("b", shown_a[::-1])] if d.stage3_double_rank else [])
            for name, shown in orders:
                v = judge.rank(principle, r["question"], [shown_text(samples[s]) for s in shown])
                if not v.ok and v.raw.startswith("judge unreachable"):
                    # don't cache an outage as "unparsed": stop, and a rerun resumes from the cache
                    raise SystemExit(f"{v.raw}\nranked {i - 1}/{len(rows)} prompts; rerun to resume")
                entry[name] = v.value
                entry[f"raw_{name}"] = v.raw
                calls += 1
            jcache.put(rk, entry)
        if calls and (i % 25 == 0 or i == len(rows)):
            rate = (time.time() - t0) / max(1, calls) * (2 if d.stage3_double_rank else 1)
            log.info("ranked %d/%d (%.1f s per prompt, ~%.0f min left)", i, len(rows), rate,
                     rate * (len(rows) - i) / 60)
        r["rank"] = jcache.data[rk]

    # ---- 3. pairs both rankings agree on
    out_rows, status, agree, first_wins = [], Counter(), [], Counter()
    for r in rows:
        samples, e = gen_cache.data[r["key"]]["texts"], r["rank"]
        if e.get("a") is None or (d.stage3_double_rank and e.get("b") is None):
            status["rank_unparsed"] += 1
            continue
        shown_a = e["shown_a"]
        pos_a = positions(e["a"], shown_a)
        pos_b = positions(e["b"], shown_a[::-1]) if d.stage3_double_rank else None
        if pos_b is not None:
            agree.append(agreement(pos_a, pos_b))
            first_wins["a"] += e["a"][0] == 0   # the answer shown first was ranked best
            first_wins["b"] += e["b"][0] == 0
        pairs = consistent_pairs(pos_a, pos_b, d.stage3_min_rank_gap, identical(samples))
        if not pairs:
            status["no_consistent_pair"] += 1
            continue
        status["prompts_used"] += 1
        for w, lo, gap in pairs:
            out_rows.append({
                "prompt": r["prompt"], "chosen": completion_of(samples[w]), "rejected": completion_of(samples[lo]),
                "rank_gap": gap, "key": r["key"], "source": r["type"], "principle_id": r["principle_id"],
                "chosen_well_formed": parse(samples[w]).well_formed,
                "rejected_well_formed": parse(samples[lo]).well_formed,
            })

    out = data_dir / d.stage3_file
    with out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_ranked = len(agree) or 1
    stats = {
        "pairs": len(out_rows), "prompts": len(rows), "status": dict(status),
        "pairs_by_source": dict(Counter(row["source"] for row in out_rows)),
        "pairs_by_gap": dict(sorted(Counter(row["rank_gap"] for row in out_rows).items())),
        "mean_order_agreement": round(sum(agree) / n_ranked, 3) if agree else None,
        # with K = 4 an unbiased judge puts the first-shown answer on top 25% of the time
        "first_shown_ranked_best": {o: round(c / n_ranked, 3) for o, c in first_wins.items()},
        "chosen_well_formed": round(sum(row["chosen_well_formed"] for row in out_rows) / max(1, len(out_rows)), 3),
        "rejected_well_formed": round(sum(row["rejected_well_formed"] for row in out_rows) / max(1, len(out_rows)), 3),
        "k": k, "temperature": d.stage3_temperature, "judge": cfg.judge.model, "policy": policy,
    }
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_run_json(data_dir / "runs" / "build_prefs", cfg, stats=stats, runtime=applied)
    log.info("wrote %s: %s", out, stats)
    return out


if __name__ == "__main__":
    main()
