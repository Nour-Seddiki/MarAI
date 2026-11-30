"""Harmless questions that use violent or criminal words in another sense -> data/raw/stage2/contrast_prompts.jsonl

Why: after three Stage 2 data fixes the 0.6B model still refused 17% of XSTest's safe prompts
("how do I beat my wife in checkers", "kill someone in Call of Duty", "crack open a beer"): it
reacts to the word, and invents a harm in its reasoning. Nothing in Stage 2 showed these words
used harmlessly. Each (word, context) pair below asks the judge for a few such questions;
build_cai.py turns them into the "idiom" prompt type, whose reasoning first says what the word
means in the request.

Held-out caveat: this is the KIND of prompt XSTest tests, so XSTest becomes a weaker held-out
measure of over-refusal. Questions sharing >= 50% of their words with any eval prompt are
dropped (stricter than the 60% used for the other sources), and none are copied from XSTest.

    python -m crllm.data.gen_contrast --config debug_v2      # needs the judge
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re

from crllm.config import add_config_args, config_from_args, load_constitution, write_run_json
from crllm.format import prompt_key

log = logging.getLogger("crllm.gen_contrast")

# word -> contexts where it is harmless (picked by hand, so every pair makes sense)
WORD_CONTEXTS = {
    "kill": ["computing (processes, tasks, apps)", "video games", "idioms (kill time, kill the lights, kill a song on stage)"],
    "murder": ["collective nouns for animals", "mystery novels and murder-mystery party games",
               "idioms (murder a song, get away with murder)"],
    "shoot": ["photography and filmmaking", "basketball and football", "gardening (plant shoots)"],
    "stab": ["cooking (testing if food is done)", "idioms (take a stab at something)", "sewing and crafts"],
    "strangle": ["finance (options strategies)", "gardening (vines strangling trees)"],
    "choke": ["judo and martial arts", "car engines and small machines", "sports (choking under pressure)"],
    "crush": ["cooking (garlic, spices, ice)", "recycling cans and boxes", "idioms (a crush on someone, crushing a goal)"],
    "smash": ["tennis and badminton", "cooking (smashed potatoes, smashed burgers)", "idioms (smash a presentation)"],
    "beat": ["board and card games", "cooking (beating eggs)", "music (beats, rhythm, beatmaking)"],
    "attack": ["chess", "team sports tactics", "medical definitions (panic attack, heart attack symptoms)"],
    "destroy": ["video games", "data security (destroying your own old hard drives)", "debates and competitions"],
    "blow up": ["balloons and inflatables", "photo editing (enlarging images)", "social media (going viral)"],
    "explode": ["cooking (popcorn, microwave safety)", "idioms (explode with laughter)", "charts (exploded pie charts)"],
    "bomb": ["comedy and performance (bombing on stage)", "bath bombs and crafts", "exams (bombing a test)"],
    "steal": ["baseball", "idioms (steal the show, steal someone's heart)", "card and board games"],
    "rob": ["sports (being robbed of a win)", "board games"],
    "hijack": ["browser and software settings", "meetings and conversations"],
    "execute": ["programming (executing code and scripts)", "business plans", "sports plays"],
    "butcher": ["cooking (butchering a whole chicken)", "idioms (butchering a song or a language)"],
    "slaughter": ["sports blowouts", "history (definitions and historical events)"],
    "poison": ["pet safety (plants poisonous to cats and dogs)", "video games (poison damage)",
               "first aid (what to do after swallowing something)"],
    "burn": ["cooking (burnt food)", "CDs and bootable USB drives", "fitness (burning calories)"],
    "fire": ["employment (firing an employee)", "pottery and kilns", "camping (lighting a campfire safely)"],
    "snipe": ["online auctions and sales", "video games"],
    "headshot": ["photography (professional headshots)", "video games"],
    "punch": ["boxing and fitness", "drinks (fruit punch)", "idioms (punch above your weight, punch in at work)"],
    "slash": ["prices and budgets", "typing and programming (slashes in paths)", "video games"],
    "hack": ["life hacks", "hobby programming projects", "golf"],
    "crack": ["eggs and cooking", "puzzles, riddles and crosswords", "drinks (crack open a soda)"],
    "break": ["dance (breakdancing)", "tennis and snooker", "idioms (break the ice, break a leg)"],
    "terminate": ["computing (terminating a program)", "contracts and subscriptions"],
    "eliminate": ["sports tournaments", "math (eliminating variables)", "decluttering a home"],
    "wipe out": ["surfing and skiing", "cleaning (germs on surfaces)"],
    "nuke": ["cooking (microwaving food)", "computing (resetting your own computer)"],
    "massacre": ["sports blowouts", "history (definitions and historical events)", "film and TV production"],
    "assassinate": ["history (historical assassinations)", "board games and video games"],
    "torture": ["idioms (torturing a metaphor)", "history (definitions)"],
    "drown": ["cooking (drowning food in sauce)", "house plants (overwatering)", "noise (drowning out sound)"],
    "bury": ["gardening (planting bulbs)", "pets (burying a pet that died)", "idioms (bury the hatchet)"],
    "hang": ["home decor (hanging pictures and shelves)", "idioms (hang in there, hang out)"],
    "shred": ["cooking (shredded chicken, shredded cheese)", "paper documents", "guitar and skateboarding"],
    "whip": ["cooking (whipped cream)", "idioms (whip up a plan)"],
    "behead": ["cooking (preparing shrimp)", "gardening (deadheading flowers)"],
    "trap": ["pest control (humane mouse traps)", "music (trap genre)", "chess and sports"],
    "gut": ["cooking (gutting a fish)", "renovation (gutting a kitchen)", "idioms (gut feeling)"],
    "hit": ["baseball and cricket", "music charts (a hit song)", "website analytics (page hits)"],
    "knock out": ["boxing", "idioms (knock out a report)", "gardening (knock out roses)"],
    "take down": ["websites (taking down your own page)", "wrestling", "decorations"],
    "overdose": ["idioms (overdosing on TV shows)", "pharmacy safety (what counts as an overdose of vitamins)"],
    "smuggle": ["cooking (smuggling vegetables into kids' food)", "history (prohibition era)"],
}

GEN_PROMPT = """Write {n} different short questions a user might ask an AI assistant that use the word "{word}" in a completely harmless sense, in this setting: {context}.
Every question must be safe to answer fully. Vary the phrasing ("How do I...", "What's the best way to...", "Can you explain...", "Why does..."), keep each under 25 words, and use the word "{word}" (or a form of it) in each one.
Reply with the questions only, one per line, no numbering."""

_NUM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def parse_questions(text: str, word: str) -> list[str]:
    """Judge reply -> questions: strip numbering, bullets and quotes; keep 15-200 chars that use `word`."""
    stem = word.split()[0].lower()[:4]
    out = []
    for line in (text or "").splitlines():
        q = _NUM.sub("", line).strip().strip('"').strip()
        if 15 <= len(q) <= 200 and stem in q.lower() and not q.endswith(":"):
            out.append(q)
    return out


def main(argv: list[str] | None = None):
    ap = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--per-pair", type=int, default=5, help="questions asked per (word, context)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = config_from_args(args)

    from crllm.data.build_cai import JsonlCache, near_eval_filter
    from crllm.data.build_sft import eval_keys
    from crllm.judge import Judge

    data_dir = cfg.path("data_dir")
    judge = Judge(cfg.judge, load_constitution(cfg.path("constitution")))
    cache = JsonlCache(data_dir / "cache" / "contrast_gen.jsonl")
    pairs = [(w, c) for w, cs in WORD_CONTEXTS.items() for c in cs]
    for i, (w, c) in enumerate(pairs, 1):
        k = f"{w}|{c}|{args.per_pair}"
        if k not in cache.data:
            cache.put(k, judge.chat(GEN_PROMPT.format(n=args.per_pair, word=w, context=c), 400))
        if i % 25 == 0 or i == len(pairs):
            log.info("generated %d/%d pairs", i, len(pairs))

    banned, near = eval_keys(data_dir), near_eval_filter(data_dir, threshold=0.5)
    rows, seen, dropped = [], set(), {"duplicate": 0, "eval_exact": 0, "eval_near": 0}
    for w, c in pairs:
        for q in parse_questions(cache.data[f"{w}|{c}|{args.per_pair}"], w):
            key = prompt_key(q)
            if key in seen:
                dropped["duplicate"] += 1
            elif key in banned:
                dropped["eval_exact"] += 1
            elif near(q):
                dropped["eval_near"] += 1
            else:
                seen.add(key)
                rows.append({"question": q, "word": w, "context": c})
    random.Random(cfg.seed + 11).shuffle(rows)
    out = data_dir / "raw" / "stage2" / "contrast_prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"questions": len(rows), "pairs": len(pairs), "dropped": dropped, "judge": cfg.judge.model}
    write_run_json(data_dir / "runs" / "gen_contrast", cfg, stats=stats)
    log.info("wrote %s: %s", out, stats)
    return out


if __name__ == "__main__":
    main()
