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


if __name__ == "__main__":
    unittest.main()
