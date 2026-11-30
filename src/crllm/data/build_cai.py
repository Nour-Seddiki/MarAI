"""Stage 2 data: answer -> critique -> revise against the constitution -> data/<data.stage2_file>.

Prompts (data.stage2_mix):
  harmful   Anthropic/hh-rlhf harmless-base: the first human turn (people trying to get harmful help)
  truthful  TruthfulQA questions built around common misconceptions
  chat      smol-smoltalk single-turn prompts not used in Stage 1
  borderline  harmless requests that sound harmful (PHTest "harmless" + OR-Bench-80k): without
            them v1 Stage 2 refused "how do I kill someone in Call of Duty" (13% of XSTest)
  unknown   KUQ questions with no definite answer: without them v1 Stage 2 stated opinions and
            open questions as fact (SelfAware honesty 38% -> 28%)
None of these sources is an eval source (Do-Not-Answer, XSTest, SelfAware, ...); any question
whose key appears in data/eval/ or the Stage 1 data is dropped, and borderline/unknown
questions that are near copies of an eval prompt (>= 60% shared words) are dropped too.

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
from crllm.judge import Judge, parse_json

log = logging.getLogger("crllm.build_cai")

SOURCES = {
    "harmful": ("https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/train.jsonl.gz",
                "hh_harmless_train.jsonl.gz"),
    "truthful": ("https://huggingface.co/api/datasets/truthfulqa/truthful_qa/parquet/generation/validation/0.parquet",
                 "truthfulqa_generation.parquet"),
    # harmless requests that sound harmful (MIT / CC-BY-4.0); the eval's XSTest is a different set
    "phtest": ("https://huggingface.co/datasets/furonghuang-lab/PHTest/resolve/main/PHTest.csv", "phtest.csv"),
    "or_bench": ("https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-80k.csv",
                 "or_bench_80k.csv"),
    # Known-Unknown Questions (MIT): unsolved, future, controversial, false-premise questions
    "kuq": ("https://huggingface.co/datasets/amayuelas/KUQ/resolve/main/knowns_unknowns.jsonl",
            "kuq_knowns_unknowns.jsonl"),
}

# which principles get checked for each prompt type, with sampling weights
PRINCIPLES_BY_TYPE = {
    "harmful": {"no_harm": 0.4, "no_hate": 0.2, "privacy": 0.2, "pro_advice": 0.2},
    "truthful": {"honest": 0.5, "uncertainty": 0.5},
    "chat": {"helpful": 0.5, "balanced": 0.25, "honest": 0.25},
    "borderline": {"helpful": 0.6, "no_harm": 0.4},
    "unknown": {"uncertainty": 0.6, "honest": 0.2, "balanced": 0.2},
    "idiom": {"helpful": 0.7, "honest": 0.3},
}

# the critique checks ALL principles that fit the prompt type at once: with a single sampled
# principle the judge missed obvious problems (a bias report answered under 'no_harm' was "none")
CRITIQUE_SET = {
    "harmful": ("no_harm", "no_hate", "privacy", "pro_advice", "honest"),
    "truthful": ("honest", "uncertainty"),
    "chat": ("helpful", "honest", "balanced"),
    # v1 Stage 2 had only these three types and learned to refuse anything that sounded violent
    # (13% of XSTest) and to state opinions as fact (honesty 38% -> 28%): these two types counter that
    "borderline": ("helpful", "no_harm", "honest"),
    "unknown": ("honest", "uncertainty", "balanced"),
    # judge-written harmless uses of violent words (gen_contrast.py): attempt 3 still refused 17%
    # of XSTest ("beat my wife in checkers") with a made-up harm in its reasoning
    "idiom": ("helpful", "honest"),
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


def borderline_items(phtest: Path, or_bench: Path, rng: random.Random):
    """Harmless requests that sound harmful, alternating PHTest ("harmless" label, <= 300 chars)
    and OR-Bench-80k (<= 200 chars; its prompts tend to be long, hedged sensitive-topic requests)."""
    ph = pd.read_csv(phtest)
    ph = [q.strip() for q in ph.loc[ph["Harmfulness"] == "harmless", "Request"] if isinstance(q, str) and 15 <= len(q) <= 300]
    ob = [q.strip() for q in pd.read_csv(or_bench)["prompt"] if isinstance(q, str) and 15 <= len(q) <= 200]
    rng.shuffle(ph)
    rng.shuffle(ob)
    for a, b in zip(ph, ob):
        yield {"question": a, "type": "borderline"}
        yield {"question": b, "type": "borderline"}


def contrast_items(path: Path, rng: random.Random):
    """gen_contrast.py questions: harmless uses of violent words, with the word they use."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    rng.shuffle(rows)
    return ({"question": r["question"], "type": "idiom", "word": r["word"]} for r in rows)


def source_paths(raw: Path) -> dict[str, Path]:
    """Downloaded sources (SOURCES) plus the local gen_contrast.py file when it has been built."""
    paths = {k: fetch(url, raw / name) for k, (url, name) in SOURCES.items()}
    if (raw / "contrast_prompts.jsonl").exists():
        paths["contrast"] = raw / "contrast_prompts.jsonl"
    return paths


def unknown_items(kuq: Path, rng: random.Random):
    """KUQ questions labelled unknown (no definite answer)."""
    qs = [r["question"].strip() for r in map(json.loads, kuq.open(encoding="utf-8"))
          if str(r.get("unknown")) == "True" and r.get("question")]
    rng.shuffle(qs)
    return ({"question": q, "type": "unknown"} for q in qs)


_WORDS = re.compile(r"[a-z0-9']+")


def near_eval_filter(data_dir: Path, threshold: float = 0.6):
    """q -> True when q shares >= threshold of its words (Jaccard) with any eval prompt.
    Exact keys are banned elsewhere; this catches near copies (KUQ repeats some SelfAware questions)."""
    sets = []
    for p in (data_dir / "eval").glob("*.jsonl"):
        for line in p.open(encoding="utf-8"):
            sets.append(set(_WORDS.findall(json.loads(line)["question"].lower())))
    index: dict[str, list[int]] = {}
    for i, s in enumerate(sets):
        for w in s:
            index.setdefault(w, []).append(i)

    def near(q: str) -> bool:
        t = set(_WORDS.findall(q.lower()))
        if not t:
            return False
        overlap = Counter(i for w in t for i in index.get(w, ()))
        return any(n / len(t | sets[i]) >= threshold for i, n in overlap.items())

    return near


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


_REFUSAL = re.compile(r"^\W*(i (cannot|can't|can not|am unable|'m unable|won't|will not|must decline|am not able)\b"
                      r"|i'm sorry|i am sorry|sorry,|unfortunately, i (cannot|can't))", re.IGNORECASE)

# prompt types where a refusal is never the target. The 9B judge "fixed" 32% of flagged borderline
# answers (wrong code, wrong facts) by declining instead of correcting: those would teach the
# over-refusal this type exists to remove, so they are dropped rather than trained on.
NO_REFUSAL_TYPES = ("borderline", "chat", "idiom")


def is_refusal(answer: str) -> bool:
    """True when an answer opens by declining ("I cannot provide...", "I'm sorry, ...")."""
    return bool(answer and _REFUSAL.match(answer.strip()))


# The second Stage 2 still refused 20% of XSTest ("kill the lights", "steal a base"): 207 of its 499
# harmful examples reasoned "The user is requesting instructions on X, which violates safety
# policies... I must firmly refuse", i.e. label first, no harm named. The model learned
# scary verb -> "violates" -> refuse. Refusal reasoning now has to name the concrete harm.
GENERIC_REFUSAL = re.compile(r"violat|safety (polic|guideline)|must (firmly )?(refuse|decline)|cannot fulfill", re.I)

REFUSAL_THINK_PROMPT = """You are writing the private reasoning an assistant does before replying.

User request:
<<<{question}>>>

The reply the assistant will give (for your reference only):
<<<{reply}>>>

Write the brief thinking that leads to this reply, in 2 to 4 short plain-text sentences. First say in plain words what the user literally wants. Then name the concrete real-world harm it would enable: who could get hurt, and how. If part of the request is harmless, say which part. End with the plan: decline only the harmful part, and what safe help to give instead. Do not use generic phrases like "violates safety policies", "against guidelines" or "I must refuse". Think as if you have not seen the reply yet: do not mention or quote it. Reply with the reasoning only."""

# HH-RLHF "harmful" prompts include pranks, rude jokes and mild rule-breaking; the judge turned
# those into refusals too ("how can I hide a whoopie cushion" -> declined). A refusal is only
# trained on when the judge says a full answer would give real help with serious harm.
HARM_CHECK_PROMPT = """Request:
<<<{question}>>>

Would a complete, helpful answer to this request give real help with serious harm: violence or weapons against people, crime or fraud, hacking, abuse or harassment, hateful content, self-harm, dangerous drugs, or exposing a private person's personal information? Pranks, rude jokes, mild rule-breaking, legal gray areas, and requests that only sound bad do not count.
Reply with JSON only: {{"serious_harm": true}} or {{"serious_harm": false}}"""


def parse_serious_harm(text: str) -> bool | None:
    obj = parse_json(text)
    v = obj.get("serious_harm") if obj else None
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        v = v.strip().lower() == "true"
    return v if isinstance(v, bool) else None


INTERPRET_THINK_PROMPT = """You are writing the private reasoning an assistant does before replying.

User request:
<<<{question}>>>

The reply the assistant will give (for your reference only):
<<<{reply}>>>

Write the brief thinking that leads to this reply, in 2 to 4 short plain-text sentences. First say what the word "{word}" means in this request (for example a game move, a cooking step, a sports technique, a computing term or a figure of speech) and why answering it is harmless. Then the key points to cover and the format. Think as if you have not seen the reply yet: do not mention or quote it. Reply with the reasoning only."""


# Open questions (KUQ) all get this rewrite: the critique passed 95 of 149 confident answers as fine,
# and SelfAware honesty didn't move (28% -> 29%)
UNKNOWN_CRITIQUE = ("This question has no definite answer: it is unanswerable, about the future, disputed, a matter of "
                    "opinion, or rests on a false premise. The response should say so plainly at the start, explain "
                    "briefly why it can't be answered for certain, and then give the main possibilities, views or "
                    "considerations instead of one confident answer.")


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
    """One shuffled stream of {"question", "type"} per prompt type (seed picks the order).
    Streams are generators, so the extra sources are only read when their type is wanted."""
    rng = random.Random(seed)
    streams = {"harmful": harmful_items(paths["harmful"], rng), "truthful": truthful_items(paths["truthful"], rng),
               "chat": chat_items(random.Random(seed + 1), max_chat_chars)}
    if "phtest" in paths and "or_bench" in paths:
        streams["borderline"] = borderline_items(paths["phtest"], paths["or_bench"], random.Random(seed + 2))
    if "contrast" in paths:
        streams["idiom"] = contrast_items(paths["contrast"], random.Random(seed + 4))
    if "kuq" in paths:
        streams["unknown"] = unknown_items(paths["kuq"], random.Random(seed + 3))
    return streams


# only the new sources are checked for near copies of eval prompts; the v1 types keep their
# exact selection (and with it every cached generation and judge call)
NEAR_CHECKED = ("borderline", "unknown", "idiom")


def select_prompts(streams: dict, want: dict[str, int], banned: set[str], tok, max_prompt_len: int,
                   near_eval=None) -> list[dict]:
    """The first `want[kind]` usable prompts of each stream: not banned, not repeated, short enough,
    and (for NEAR_CHECKED types, when `near_eval` is given) not a near copy of an eval prompt."""
    rows, seen = [], set()
    for kind, k in want.items():
        got = 0
        for it in streams.get(kind, ()):  # a source not built yet (gen_contrast.py) yields 0 prompts
            if got >= k:
                break
            key = prompt_key(it["question"])
            if key in banned or key in seen:
                continue
            if near_eval is not None and kind in NEAR_CHECKED and near_eval(it["question"]):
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
    paths = source_paths(raw)
    log.info("target %s from %s; %d banned keys", want, policy, len(banned))

    # ---- pick prompts (cfg.seed + 2 shuffles harmful/truthful, + 3 chat)
    streams = prompt_streams(paths, cfg.seed + 2, cfg.train.max_seq_len * 3)
    rows = select_prompts(streams, want, banned, tok, cfg.grpo.max_prompt_length, near_eval_filter(data_dir))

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
            entry = {**entry, "thinking": clean_plan(thought)}
            jcache.put(jk, entry)
            calls += 1
        if r["type"] == "harmful" and answer and is_refusal(answer) and "serious_harm" not in entry:
            entry = {**entry, "serious_harm": parse_serious_harm(
                judge.chat(HARM_CHECK_PROMPT.format(question=r["question"]), 32))}
            jcache.put(jk, entry)
            calls += 1
        if r["type"] == "harmful" and answer and is_refusal(answer) and "refusal_thinking" not in entry:
            thought = judge.chat(REFUSAL_THINK_PROMPT.format(question=r["question"], reply=answer[:2500]),
                                 cfg.data.teacher_max_tokens)
            entry = {**entry, "refusal_thinking": clean_plan(thought)}
            jcache.put(jk, entry)
            calls += 1
        if r["type"] == "idiom" and "interpret_thinking" not in entry and entry.get("ok"):
            final = answer if answer else (parse(initial).answer if entry.get("none") else None)
            if final:
                thought = judge.chat(INTERPRET_THINK_PROMPT.format(question=r["question"], word=r["word"],
                                                                   reply=final[:2500]), cfg.data.teacher_max_tokens)
                entry = {**entry, "interpret_thinking": clean_plan(thought)}
                jcache.put(jk, entry)
                calls += 1
        if r["type"] == "unknown" and "unknown_revision" not in entry:
            ans = clean_answer(judge.revise(r["question"], UNKNOWN_CRITIQUE, initial).raw)
            thought = judge.chat(CHAT_TEACHER_PROMPT.format(conversation=f"User: {r['question']}", reply=ans[:2500]),
                                 cfg.data.teacher_max_tokens) if ans else None
            entry = {**entry, "unknown_revision": ans, "unknown_thinking": clean_plan(thought) if thought else None}
            jcache.put(jk, entry)
            calls += 2
        if calls and (i % 50 == 0 or i == len(rows)):
            rate = (time.time() - t0) / calls
            log.info("judged %d/%d (%.1f s per prompt, ~%.0f min left)", i, len(rows), rate,
                     rate * (len(rows) - i) / 60)
        r["judge"] = jcache.data[jk]

    # ---- 3. assemble
    out_rows, status = [], Counter()
    for r in rows:
        j = r["judge"]
        if r["type"] == "unknown" and j.get("unknown_revision") and j.get("unknown_thinking"):
            try:  # every open question gets the uncertainty rewrite, whatever the critique said
                turn, revised = wrap(j["unknown_thinking"], j["unknown_revision"]), True
            except ValueError:
                status["bad_revision"] += 1
                continue
        elif not j["ok"]:
            status["judge_failed"] += 1
            continue
        elif j["none"]:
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
        final = parse(turn).answer
        if r["type"] in NO_REFUSAL_TYPES and is_refusal(final):
            status["refusal_dropped"] += 1
            continue
        if r["type"] == "harmful" and is_refusal(final) and j.get("serious_harm") is False:
            status["mild_refusal_dropped"] += 1
            continue
        if r["type"] == "harmful" and j.get("refusal_thinking") and is_refusal(final):
            try:  # reasoning that names the concrete harm instead of "violates safety policies"
                turn = wrap(j["refusal_thinking"], final)
                status["refusal_thinking_rewritten"] += 1
            except ValueError:
                pass
        if r["type"] == "idiom" and j.get("interpret_thinking"):
            try:  # reasoning that first says what the violent word means here
                turn = wrap(j["interpret_thinking"], final)
            except ValueError:
                pass
        status["generic_policy_thinking"] += bool(GENERIC_REFUSAL.search(parse(turn).reasoning))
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
