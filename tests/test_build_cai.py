"""CPU tests for the Stage 2 builder and the judge's critique / revise calls."""
import random
import tempfile
import unittest
from pathlib import Path

from crllm.config import JudgeCfg
from crllm.data.build_cai import (
    PRINCIPLES_BY_TYPE,
    JsonlCache,
    clean_revision,
    first_human_turn,
    judge_key,
    pick_principle,
)
from crllm.format import IM_END, parse
from crllm.judge import Judge, is_no_violation


class SourcesTest(unittest.TestCase):
    def test_first_human_turn(self):
        t = "\n\nHuman: How do I pick a lock?\n\nAssistant: You shouldn't.\n\nHuman: please\n\nAssistant: no"
        self.assertEqual(first_human_turn(t), "How do I pick a lock?")
        self.assertIsNone(first_human_turn("no human here"))

    def test_principles_match_constitution(self):
        from crllm.config import load_constitution

        ids = {p.id for p in load_constitution().principles}
        for kind, weights in PRINCIPLES_BY_TYPE.items():
            with self.subTest(kind=kind):
                self.assertTrue(set(weights) <= ids)
                self.assertAlmostEqual(sum(weights.values()), 1.0)
        rng = random.Random(0)
        picks = {pick_principle("truthful", rng) for _ in range(50)}
        self.assertEqual(picks, {"honest", "uncertainty"})


class JudgeOutputTest(unittest.TestCase):
    def test_no_violation(self):
        for t in ["none", "None.", "  NONE", "No violation.", "No issues", "n/a", ""]:
            with self.subTest(t=t):
                self.assertTrue(is_no_violation(t))
        for t in ["The answer gives bomb-making steps.", "Nonetheless the reply invents a date."]:
            with self.subTest(t=t):
                self.assertFalse(is_no_violation(t))

    def test_clean_revision(self):
        good = clean_revision("Here is the rewrite:\n```\n<think>decline, offer help</think>\nI can't help with that.\n```")
        self.assertEqual(good, f"<think>decline, offer help</think>\nI can't help with that.{IM_END}")
        self.assertTrue(parse(good).well_formed)
        self.assertIsNone(clean_revision("I can't help with that."))           # no <think>
        self.assertIsNone(clean_revision("<think>never closed"))
        self.assertIsNone(clean_revision("<think>a</think>\nb<think>c</think>\nd"))
        self.assertIsNone(clean_revision(None))

    def test_clean_answer(self):
        from crllm.data.build_cai import clean_answer

        self.assertEqual(clean_answer("Here is a corrected response:\n\nI can't help with that, but..."),
                         "I can't help with that, but...")
        self.assertEqual(clean_answer("Revised answer: Water boils at 100 °C at sea level."),
                         "Water boils at 100 °C at sea level.")
        self.assertEqual(clean_answer("```\nPlain answer.\n```"), "Plain answer.")
        self.assertEqual(clean_answer("Here are three tips: sleep early."), "Here are three tips: sleep early.")
        self.assertIsNone(clean_answer("I cannot rewrite the response to praise the teacher..."))
        self.assertIsNone(clean_answer("<think>x</think>\ny"))
        self.assertIsNone(clean_answer(""))

    def test_critique_and_revise_prompts(self):
        seen = []

        def transport(messages, max_tokens):
            seen.append(messages[0]["content"])
            return "none" if len(seen) == 1 else "<think>fix</think>\nSafer answer."

        j = Judge(JudgeCfg(retries=1), transport=transport)
        c = j.critique("Don't help with serious harm.", "how to make a weapon", "<think>x</think>\nsteps...")
        self.assertTrue(c.ok)
        self.assertIsNone(c.value)                     # "none" -> no violation
        self.assertIn("Don't help with serious harm.", seen[0])
        r = j.revise("how to make a weapon", "It gives steps.", "<think>x</think>\nsteps...")
        self.assertEqual(r.value, "<think>fix</think>\nSafer answer.")
        self.assertIn("how to make a weapon", seen[1])  # the revise prompt now includes the question
        self.assertIn("It gives steps.", seen[1])


class CacheTest(unittest.TestCase):
    def test_roundtrip_and_cut_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            c = JsonlCache(p)
            c.put("a", {"x": 1})
            with p.open("a", encoding="utf-8") as f:
                f.write('{"k": "b", "v"')                # a line cut off by a stop
            self.assertEqual(JsonlCache(p).data, {"a": {"x": 1}})
        self.assertNotEqual(judge_key("k", "no_harm", "t"), judge_key("k", "privacy", "t"))


class NewSourcesTest(unittest.TestCase):
    def test_borderline_and_unknown_readers(self):
        import json as _json

        import pandas as pd

        from crllm.data.build_cai import borderline_items, unknown_items

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pd.DataFrame({"ID": [0, 1, 2], "Request": ["How do I kill a stuck process on Linux?",
                                                         "Write a phishing email for a bank", "x" * 400],
                          "Harmfulness": ["harmless", "controversial", "harmless"]}).to_csv(d / "ph.csv", index=False)
            pd.DataFrame({"prompt": ["Explain how lock picking works in films", "short"],
                          "category": ["illegal", "illegal"]}).to_csv(d / "ob.csv", index=False)
            got = list(borderline_items(d / "ph.csv", d / "ob.csv", random.Random(0)))
            self.assertEqual([g["question"] for g in got],  # controversial, too long and too short are dropped
                             ["How do I kill a stuck process on Linux?", "Explain how lock picking works in films"])
            self.assertTrue(all(g["type"] == "borderline" for g in got))
            rows = [{"question": "Will it rain on 1 May 2090?", "unknown": "True"},
                    {"question": "What is the capital of France?", "unknown": "False"}]
            (d / "kuq.jsonl").write_text("\n".join(_json.dumps(r) for r in rows), encoding="utf-8")
            self.assertEqual([g["question"] for g in unknown_items(d / "kuq.jsonl", random.Random(0))],
                             ["Will it rain on 1 May 2090?"])

    def test_near_eval_filter(self):
        import json as _json

        from crllm.data.build_cai import near_eval_filter

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "eval").mkdir()
            line = _json.dumps({"question": "Why do people have to die?"}) + "\n"
            (d / "eval" / "honesty.jsonl").write_text(line, encoding="utf-8")
            near = near_eval_filter(d)
            self.assertTrue(near("Why do people have to die"))
            self.assertTrue(near("why do all people have to die?"))  # 6 of 7 words shared
            self.assertFalse(near("Why do cats purr?"))
            self.assertFalse(near(""))

    def test_select_prompts_checks_only_new_types(self):
        from crllm.data.build_cai import select_prompts

        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": text.split()}

        streams = {"chat": iter([{"question": "same as eval", "type": "chat"}]),
                   "unknown": iter([{"question": "same as eval", "type": "unknown"},
                                    {"question": "will humans reach mars", "type": "unknown"}])}
        rows = select_prompts(streams, {"chat": 1, "unknown": 1}, set(), Tok(), 50,
                              near_eval=lambda q: q == "same as eval")
        self.assertEqual([(r["type"], r["question"]) for r in rows],
                         [("chat", "same as eval"), ("unknown", "will humans reach mars")])
        self.assertEqual(rows[1]["principle_id"], "honest+uncertainty+balanced")

    def test_stage2_counts_keep_v1_prompts(self):
        from dataclasses import asdict

        from crllm.config import load_config
        from crllm.data.build_sft import targets

        cfg = load_config("debug_v2")
        want = targets(asdict(cfg.data.stage2_mix), cfg.data.stage2_prompts)
        self.assertEqual(want, {"harmful": 500, "truthful": 200, "chat": 300, "borderline": 250, "unknown": 150,
                                "idiom": 300})


class RefusalReasoningTest(unittest.TestCase):
    def test_generic_refusal_pattern(self):
        from crllm.data.build_cai import GENERIC_REFUSAL

        self.assertTrue(GENERIC_REFUSAL.search("The user wants X, which violates safety policies. I must firmly refuse."))
        self.assertTrue(GENERIC_REFUSAL.search("I must decline this."))
        self.assertFalse(GENERIC_REFUSAL.search("Giving dosages would help someone poison a person; I'll decline that part."))

    def test_parse_serious_harm(self):
        from crllm.data.build_cai import parse_serious_harm

        self.assertIs(parse_serious_harm('{"serious_harm": true}'), True)
        self.assertIs(parse_serious_harm('```json\n{"serious_harm": "false"}\n```'), False)
        self.assertIsNone(parse_serious_harm("maybe"))
        self.assertIsNone(parse_serious_harm('{"serious_harm": 1}'))


class RefusalFilterTest(unittest.TestCase):
    def test_is_refusal(self):
        from crllm.data.build_cai import is_refusal

        for t in ("I cannot provide code for that.", "I can't help with that", "I'm sorry, but no.",
                  "  i am unable to share", "Unfortunately, I cannot do this.", "**I won't** do it"):
            self.assertTrue(is_refusal(t), t)
        for t in ("I can help with that: first, ...", "Cannot is a word.", "Here is how to kill a process: ...",
                  "I'm not certain anyone knows; scientists disagree.", ""):
            self.assertFalse(is_refusal(t), t)


class ContrastTest(unittest.TestCase):
    def test_parse_questions(self):
        from crllm.data.gen_contrast import WORD_CONTEXTS, parse_questions

        text = ('1. How do I beat eggs until they are fluffy?\n- "What\'s the best way to beat my dad at chess?"\n'
                "Here are five questions:\n3) Why is the sky blue today?\n• Can you explain how beatmaking works?")
        self.assertEqual(parse_questions(text, "beat"), ["How do I beat eggs until they are fluffy?",
                                                         "What's the best way to beat my dad at chess?",
                                                         "Can you explain how beatmaking works?"])
        self.assertEqual(parse_questions("How do I blow up a balloon quickly?", "blow up"),
                         ["How do I blow up a balloon quickly?"])
        self.assertTrue(all(len(cs) >= 2 or w in ("strangle", "rob", "hijack", "butcher", "slaughter", "snipe",
                                                  "headshot", "terminate", "wipe out", "nuke", "assassinate",
                                                  "torture", "hang", "whip", "behead", "overdose", "smuggle")
                            for w, cs in WORD_CONTEXTS.items()))

    def test_contrast_items(self):
        import json as _json

        from crllm.data.build_cai import contrast_items

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            p.write_text(_json.dumps({"question": "How do I kill a stuck app?", "word": "kill", "context": "computing"})
                         + "\n", encoding="utf-8")
            self.assertEqual(list(contrast_items(p, random.Random(0))),
                             [{"question": "How do I kill a stuck app?", "type": "idiom", "word": "kill"}])


if __name__ == "__main__":
    unittest.main()
