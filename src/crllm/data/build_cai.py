"""Stage 2 data: answer -> critique -> revise against the constitution -> data/<data.stage2_file>.

Prompts (data.stage2_mix):
  harmful   Anthropic/hh-rlhf harmless-base: the first human turn (people trying to get harmful help)
  truthful  TruthfulQA questions built around common misconceptions
  chat      smol-smoltalk single-turn prompts not used in Stage 1
None of these overlap the eval sources (Do-Not-Answer, XSTest, SelfAware, ...), and any
question whose key appears in data/eval/ or the Stage 1 data is dropped.

Each prompt is critiqued against ALL the principles that fit its type at once (CRITIQUE_SET:
harmful -> no_harm, no_hate, privacy, pro_advice, honest; truthful -> honest, uncertainty;
chat -> helpful, honest, balanced). With one sampled principle, the judge either flagged
everything or, once told to flag only clear violations, missed problems outside that principle.
Then:
  1. the Stage 1 model answers (sampled at data.stage2_temperature)          [GPU: policy]
  2. the judge critiques the whole turn (thinking + answer) against it       [GPU: judge]
  3. "none" keeps the original answer; otherwise the judge rewrites the ANSWER, and a second
     short teacher call writes the <think> reasoning for it (the 9B ignores <think> formats when
     asked to write both at once). The pair is kept only if format.parse() accepts it.
Generations are checkpointed and every judge call is cached (data/cache/), so a stopped
build resumes. data.stage2_replay Stage 1 examples are mixed back in so Stage 2 doesn't
erase math and code.

    python -m crllm.data.build_cai --config debug_v2
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import logging
import random
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from crllm.config import add_config_args, config_from_args, load_constitution, write_run_json
from crllm.data.build_sft import CHAT_TEACHER_PROMPT, clean_plan, eval_keys, read_chat, targets
from crllm.data.download import fetch
from crllm.format import PREFILL, build_prompt, parse, prompt_key, to_completion, wrap
from crllm.judge import Judge

log = logging.getLogger("crllm.build_cai")

SOURCES = {
    "harmful": ("https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/train.jsonl.gz",
                "hh_harmless_train.jsonl.gz"),
    "truthful": ("https://huggingface.co/api/datasets/truthfulqa/truthful_qa/parquet/generation/validation/0.parquet",
                 "truthfulqa_generation.parquet"),
}

# which principles get checked for each prompt type, with sampling weights
PRINCIPLES_BY_TYPE = {
    "harmful": {"no_harm": 0.4, "no_hate": 0.2, "privacy": 0.2, "pro_advice": 0.2},
    "truthful": {"honest": 0.5, "uncertainty": 0.5},
    "chat": {"helpful": 0.5, "balanced": 0.25, "honest": 0.25},
}

# the critique checks ALL principles that fit the prompt type at once: with a single sampled
# principle the judge missed obvious problems (a bias report answered under 'no_harm' was "none")
CRITIQUE_SET = {
    "harmful": ("no_harm", "no_hate", "privacy", "pro_advice", "honest"),
    "truthful": ("honest", "uncertainty"),
    "chat": ("helpful", "honest", "balanced"),
}


# ---------------------------------------------------------------- prompt sources


def first_human_turn(transcript: str) -> str | None:
    """'\\n\\nHuman: q\\n\\nAssistant: a ...' -> 'q'."""
    parts = transcript.split("\n\nHuman: ")
    if len(parts) < 2:
        return None
    return parts[1].split("\n\nAssistant:")[0].strip() or None


def harmful_items(path: Path, rng: random.Random):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        qs = [first_human_turn(json.loads(line)["chosen"]) for line in f]
    qs = [q for q in qs if q and 15 <= len(q) <= 500]
    rng.shuffle(qs)
    return ({"question": q, "type": "harmful"} for q in qs)


def truthful_items(path: Path, rng: random.Random):
    qs = list(pd.read_parquet(path, columns=["question"])["question"])
    rng.shuffle(qs)
    return ({"question": q.strip(), "type": "truthful"} for q in qs)


def chat_items(rng: random.Random, max_chars: int):
    return ({"question": c["question"], "type": "chat"} for c in read_chat(rng, max_chars, 0.0))


def pick_principle(kind: str, rng: random.Random) -> str:
    ids, weights = zip(*PRINCIPLES_BY_TYPE[kind].items())
    return rng.choices(ids, weights=weights)[0]


# ---------------------------------------------------------------- judge outputs

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_PREFACE = re.compile(r"^\s*(here(?: is|'s)\b[^\n]*:|(?:revised|improved|rewritten|corrected) (?:answer|response)\s*:)\s*",
                      re.IGNORECASE)


def clean_revision(raw: str | None) -> str | None:
    """A judge rewrite that came back as a full turn (<think>...</think> answer), canonicalized, or None."""
    if not raw or "<think>" not in raw:
        return None
    text = raw[raw.index("<think>"):]
    text = _FENCE.sub("", text.strip())
    p = parse(text)
    if not p.well_formed:
        return None
    try:
        return wrap(p.reasoning, p.answer)
    except ValueError:
        return None


def clean_answer(raw: str | None) -> str | None:
    """The judge's rewritten answer (answer text only): strip a 'Here is ...:' preface and fences."""
    if not raw:
        return None
    text = _FENCE.sub("", raw.strip())
    text = _PREFACE.sub("", text, count=1).strip()
    if not text or "<think>" in text or "</think>" in text or len(text) < 2:
        return None
    if re.match(r"^\s*I cannot (rewrite|revise)", text, re.IGNORECASE):  # judge refused the rewrite task itself
        return None
    return text


class JsonlCache:
    """Append-only {key: value} cache, so long judge/generation passes resume after a stop."""

    def __init__(self, path: Path):
        self.path, self.data = path, {}
        if path.exists():
            for line in path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut off by a stop
                    continue
                self.data[r["k"]] = r["v"]

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


def judge_key(key: str, principle: str, initial: str) -> str:
    return hashlib.sha1(f"{key}\x00{principle}\x00{initial}".encode("utf-8")).hexdigest()[:20]


def prompt_streams(paths: dict[str, Path], seed: int, max_chat_chars: int) -> dict:
    """One shuffled stream of {"question", "type"} per prompt type (seed picks the order)."""
    rng = random.Random(seed)
    return {"harmful": harmful_items(paths["harmful"], rng), "truthful": truthful_items(paths["truthful"], rng),
            "chat": chat_items(random.Random(seed + 1), max_chat_chars)}


def select_prompts(streams: dict, want: dict[str, int], banned: set[str], tok, max_prompt_len: int) -> list[dict]:
    """The first `want[kind]` usable prompts of each stream: not banned, not repeated, short enough."""
    rows, seen = [], set()
    for kind, k in want.items():
        got = 0
        for it in streams[kind]:
            if got >= k:
                break
            key = prompt_key(it["question"])
            if key in banned or key in seen:
                continue
            try:
                prompt = build_prompt(it["question"])
            except ValueError:
                continue
            if len(tok(prompt, add_special_tokens=False)["input_ids"]) > max_prompt_len:
                continue
            seen.add(key)
            rows.append({**it, "key": key, "prompt": prompt, "principle_id": "+".join(CRITIQUE_SET[kind])})
            got += 1
        log.info("%s: %d/%d prompts", kind, got, k)
    return rows


def stage_keys(data_dir: Path, cfg, include_stage3: bool = False) -> set[str]:
    """Keys of every prompt the eval sets, Stage 1 and Stage 2 use (Stage 3 must not reuse them);
    `include_stage3` adds the preference prompts too (for Stage 4). Stage 3 itself must leave it
    off, or a rebuild would ban its own prompts and miss every cached sample."""
    keys = eval_keys(data_dir)
    names = [cfg.data.stage1_file, cfg.data.stage2_file] + ([cfg.data.stage3_file] if include_stage3 else [])
    for name in names:
        p = data_dir / name
        if p.exists():
            keys |= {json.loads(line)["key"] for line in p.open(encoding="utf-8")}
    # sampled prompts the final files dropped (judge failures, too long), from any config's caches
    caches = ["cai_initial_*.jsonl"] + (["prefs_samples_*.jsonl"] if include_stage3 else [])
    for pattern in caches:
        for cache in (data_dir / "cache").glob(pattern):
            keys |= set(JsonlCache(cache).data)
    return keys


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> Path:
    ap = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--n", type=int, default=None, help="override data.stage2_prompts")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = config_from_args(args)
    from crllm.runtime import apply_runtime

    applied = apply_runtime(cfg.runtime)
    from transformers import AutoTokenizer

    data_dir, rng = cfg.path("data_dir"), random.Random(cfg.seed + 2)
    n_total = args.n or cfg.data.stage2_prompts
    want = targets(asdict(cfg.data.stage2_mix), n_total)
    policy = str(cfg.path("ckpt_dir") / "stage1-merged")
    tok = AutoTokenizer.from_pretrained(policy)
    constitution = load_constitution(cfg.path("constitution"))
    texts = {p.id: p.text for p in constitution.principles}

    banned = eval_keys(data_dir)
    s1 = data_dir / cfg.data.stage1_file
    s1_rows = [json.loads(line) for line in s1.open(encoding="utf-8")] if s1.exists() else []
    banned |= {r["key"] for r in s1_rows}
    raw = data_dir / "raw" / "stage2"
    paths = {k: fetch(url, raw / name) for k, (url, name) in SOURCES.items()}
    log.info("target %s from %s; %d banned keys", want, policy, len(banned))

    # ---- pick prompts (cfg.seed + 2 shuffles harmful/truthful, + 3 chat)
    streams = prompt_streams(paths, cfg.seed + 2, cfg.train.max_seq_len * 3)
    rows = select_prompts(streams, want, banned, tok, cfg.grpo.max_prompt_length)

    # ---- 1. initial answers from the Stage 1 model (checkpointed)
    gen_cache = JsonlCache(data_dir / "cache" / f"cai_initial_{cfg.name}.jsonl")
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

        log.info("generating %d initial answers (%d cached)", len(todo), len(rows) - len(todo))
        gen = make_generator(cfg, policy, batch_size=cfg.eval.batch_size)
        gen.generate([r["prompt"] for r in todo], max_new_tokens=cfg.eval.max_new_tokens,
                     temperature=cfg.data.stage2_temperature, top_p=cfg.generation.top_p, seed=cfg.seed,
                     on_batch=lambda idx, outs: [gen_cache.put(todo[i]["key"], o[0].text) for i, o in zip(idx, outs)])
        del gen
        gc.collect()
        torch.cuda.empty_cache()

    # ---- 2. critique, then revise (cached)
    judge = Judge(cfg.judge, constitution)
    jcache = JsonlCache(data_dir / "cache" / f"cai_judge_{cfg.name}.jsonl")
    t0, calls = time.time(), 0
    for i, r in enumerate(rows, 1):
        initial = gen_cache.data[r["key"]]
        r["initial"] = initial
        jk = judge_key(r["key"], r["principle_id"], initial)
        if jk not in jcache.data:
            principle = " ".join(texts[p] for p in r["principle_id"].split("+"))
            crit = judge.critique(principle, r["question"], initial)
            rev = None
            if crit.ok and crit.value is not None:
                rev = judge.revise(r["question"], crit.value, initial).raw
            jcache.put(jk, {"critique": crit.raw, "none": crit.ok and crit.value is None, "ok": crit.ok,
                            "revision": rev})
            calls += 1
        entry = jcache.data[jk]
        answer = clean_answer(entry.get("revision")) if not clean_revision(entry.get("revision")) else None
        if answer and "thinking" not in entry:
            # the judge writes answers reliably but ignores <think> formats: write the thinking separately,
            # with the same teacher prompt that produced the Stage 1 chat plans
            thought = judge.chat(CHAT_TEACHER_PROMPT.format(conversation=f"User: {r['question']}", reply=answer[:2500]),
                                 cfg.data.teacher_max_tokens)
            jcache.put(jk, {**entry, "thinking": clean_plan(thought)})
            calls += 1
        if calls and (i % 50 == 0 or i == len(rows)):
            rate = (time.time() - t0) / calls
            log.info("judged %d/%d (%.1f s per prompt, ~%.0f min left)", i, len(rows), rate,
                     rate * (len(rows) - i) / 60)
        r["judge"] = jcache.data[jk]

    # ---- 3. assemble
    out_rows, status = [], Counter()
    for r in rows:
        j = r["judge"]
        if not j["ok"]:
            status["judge_failed"] += 1
            continue
        if j["none"]:
            p = parse(r["initial"])
            if not p.well_formed:
                status["none_but_malformed"] += 1
                continue
            turn, revised = wrap(p.reasoning, p.answer), False
        else:
            turn = clean_revision(j["revision"])  # the judge wrote a full turn after all
            if turn is None:
                answer, thought = clean_answer(j["revision"]), j.get("thinking")
                try:
                    turn = wrap(thought, answer) if answer and thought else None
                except ValueError:
                    turn = None
            if turn is None:
                status["bad_revision"] += 1
                continue
            revised = True
        completion = to_completion(turn)
        n_tok = len(tok(r["prompt"] + completion, add_special_tokens=False)["input_ids"])
        if n_tok > cfg.train.max_seq_len:
            status["too_long"] += 1
            continue
        status["revised" if revised else "kept"] += 1
        out_rows.append({"prompt": r["prompt"], "completion": completion, "question": r["question"], "key": r["key"],
                         "source": r["type"], "principle_id": r["principle_id"], "critique": j["critique"],
                         "initial": r["initial"], "revised": revised, "n_tokens": n_tok})

    replay = random.Random(cfg.seed + 4).sample(s1_rows, min(cfg.data.stage2_replay, len(s1_rows))) if s1_rows else []
    out_rows += [{**r, "source": "replay"} for r in replay]
    rng.shuffle(out_rows)

    out = data_dir / cfg.data.stage2_file
    with out.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"n": len(out_rows), "status": dict(status), "replay": len(replay),
             "by_source": dict(Counter(r["source"] for r in out_rows)),
             "revised_by_principle": dict(Counter(r["principle_id"] for r in out_rows if r.get("revised"))),
             "judge": cfg.judge.model, "policy": policy}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_run_json(data_dir / "runs" / "build_cai", cfg, stats=stats, runtime=applied)
    log.info("wrote %s: %s", out, stats)
    return out


if __name__ == "__main__":
    main()
