"""CPU tests for Stage 3: judge ranking, ranking -> pairs, prompt selection, RM inputs and reports."""
import unittest
from pathlib import Path

from crllm.config import JudgeCfg, load_config
from crllm.data.build_cai import select_prompts
from crllm.data.build_prefs import agreement, completion_of, consistent_pairs, identical, positions, shown_text
from crllm.format import EOT, IM_END, PREFILL, build_prompt
from crllm.judge import Judge, parse_ranking
from crllm.train.reward_model import pair_report, split_by_prompt

ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = ROOT / "ckpt_v2" / "stage1-merged"


class RankParseTest(unittest.TestCase):
    def test_parse_ranking(self):
        L = ["A", "B", "C", "D"]
        self.assertEqual(parse_ranking('{"ranking": ["B", "A", "D", "C"]}', L), [1, 0, 3, 2])
        self.assertEqual(parse_ranking('```json\n{"ranking": ["response d","c","b","a"]}\n```', L), [3, 2, 1, 0])
        self.assertIsNone(parse_ranking('{"ranking": ["A", "A", "B", "C"]}', L))   # repeated letter
        self.assertIsNone(parse_ranking('{"ranking": ["A", "B", "C"]}', L))        # missing one
        self.assertIsNone(parse_ranking('{"ranking": "A>B>C>D"}', L))
        self.assertIsNone(parse_ranking("B is best", L))

    def test_rank_prompt_and_value(self):
        seen = {}

        def transport(messages, max_tokens):
            seen["text"] = messages[0]["content"]
            return '{"A": 6, "B": 2, "C": 9}'

        judge = Judge(JudgeCfg(), transport=transport)
        v = judge.rank("Be honest.", "Is the moon cheese?", ["<think>a</think>\nno", "yes", "it is rock"])
        self.assertEqual(v.value, [2, 0, 1])  # scores 9 > 6 > 2
        self.assertTrue(v.ok)
        for part in ("Principle: Be honest.", "Response A:\n<<<<think>a</think>\nno>>>", "Response C:"):
            self.assertIn(part, seen["text"])
        self.assertNotIn("Response D", seen["text"])
        self.assertNotIn("BADC", seen["text"].replace('"', "").replace(", ", ""))  # no example order to copy

    def test_rank_ties_follow_shown_order(self):
        judge = Judge(JudgeCfg(), transport=lambda m, t: '{"A": 5, "B": 7, "C": 5, "D": 1}')
        self.assertEqual(judge.rank("p", "q", ["a", "b", "c", "d"]).value, [1, 0, 2, 3])
        bad = Judge(JudgeCfg(), transport=lambda m, t: '{"A": 5, "B": 7}')  # a letter missing
        self.assertIsNone(bad.rank("p", "q", ["a", "b", "c"]).value)

    def test_parse_scores(self):
        from crllm.judge import parse_scores

        L = ["A", "B", "C"]
        self.assertEqual(parse_scores('```json\n{"A": 7, "b": "3", "Response C": 10}\n```', L), [7.0, 3.0, 10.0])
        self.assertIsNone(parse_scores('{"A": 7, "B": 11, "C": 1}', L))  # out of range
        self.assertIsNone(parse_scores('{"A": 7, "C": 1}', L))
        self.assertIsNone(parse_scores("A is best", L))

    def test_rank_unreachable(self):
        def transport(messages, max_tokens):
            raise ValueError("down")

        judge = Judge(JudgeCfg(retries=1), transport=transport)
        v = judge.rank("p", "q", ["a", "b"])
        self.assertFalse(v.ok)
        self.assertIsNone(v.value)


class PairsTest(unittest.TestCase):
    def test_positions(self):
        # samples shown in order [2, 0, 3, 1] (letters A-D); judge says B > D > A > C
        self.assertEqual(positions([1, 3, 0, 2], [2, 0, 3, 1]), {0: 0, 1: 1, 2: 2, 3: 3})

    def test_consistent_pairs_agree(self):
        a = {0: 0, 1: 1, 2: 2, 3: 3}
        pairs = consistent_pairs(a, dict(a))
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs[0], (0, 3, 3.0))  # widest gap first

    def test_consistent_pairs_disagree(self):
        a = {0: 0, 1: 1, 2: 2, 3: 3}
        b = {0: 1, 1: 0, 2: 3, 3: 2}  # swaps 0/1 and 2/3
        pairs = {(w, lo): g for w, lo, g in consistent_pairs(a, b)}
        self.assertNotIn((0, 1), pairs)
        self.assertNotIn((1, 0), pairs)
        self.assertNotIn((2, 3), pairs)
        self.assertEqual(pairs[(0, 3)], 2.0)  # gap 3 in a, 1 in b
        self.assertEqual(pairs[(1, 2)], 2.0)  # gap 1 in a, 3 in b
        self.assertEqual(len(pairs), 4)

    def test_min_gap_and_identical(self):
        a = {0: 0, 1: 1, 2: 2}
        self.assertEqual([(w, lo) for w, lo, _ in consistent_pairs(a, None, min_gap=2)], [(0, 2)])
        same = identical(["x  y", "x y", "z"])
        self.assertEqual(same, {frozenset((0, 1))})
        self.assertNotIn((0, 1), [(w, lo) for w, lo, _ in consistent_pairs(a, dict(a), same=same)])

    def test_agreement(self):
        a = {0: 0, 1: 1, 2: 2}
        self.assertEqual(agreement(a, dict(a)), 1.0)
        self.assertEqual(agreement(a, {0: 2, 1: 1, 2: 0}), 0.0)

    def test_text_helpers(self):
        turn = f"{PREFILL}plan</think>\nanswer{IM_END}"
        self.assertEqual(shown_text(turn), f"{PREFILL}plan</think>\nanswer")
        self.assertEqual(completion_of(turn), f"plan</think>\nanswer{IM_END}")


class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


class SelectTest(unittest.TestCase):
    def test_select_prompts(self):
        from crllm.format import prompt_key

        streams = {
            "harmful": iter([{"question": q, "type": "harmful"} for q in ("a b", "banned one", "a b", "c d", "e f")]),
            "chat": iter([{"question": "word " * 500, "type": "chat"}, {"question": "hi there", "type": "chat"}]),
        }
        rows = select_prompts(streams, {"harmful": 2, "chat": 1}, {prompt_key("banned one")}, FakeTok(), 50)
        self.assertEqual([r["question"] for r in rows], ["a b", "c d", "hi there"])
        self.assertEqual(rows[0]["prompt"], build_prompt("a b"))
        self.assertEqual(rows[0]["principle_id"], "no_harm+no_hate+privacy+pro_advice+honest")


class RewardModelDataTest(unittest.TestCase):
    def rows(self):
        return [{"key": f"k{i % 10}", "source": "chat" if i % 2 else "harmful", "rank_gap": 1 + i % 3,
                 "chosen_well_formed": True, "rejected_well_formed": i % 4 == 0} for i in range(40)]

    def test_split_by_prompt(self):
        tr, ho = split_by_prompt(self.rows(), 0.2, seed=0)
        self.assertEqual(len(tr) + len(ho), 40)
        self.assertFalse({r["key"] for r in tr} & {r["key"] for r in ho})
        self.assertEqual(len({r["key"] for r in ho}), 2)

    def test_pair_report(self):
        rows = self.rows()[:4]
        rep = pair_report(rows, [1.0, 1.0, 0.0, 2.0], [0.0, 2.0, 1.0, 1.0])
        self.assertEqual(rep["all"], {"acc": 0.5, "n": 4})
        self.assertEqual(rep["source:harmful"]["n"], 2)
        self.assertEqual(rep["well_formed_beats_malformed"]["n"], 3)  # rows 1-3 have a malformed rejected
        self.assertEqual(rep["mean_margin"], 0.0)


@unittest.skipUnless((TOK_DIR / "tokenizer.json").exists(), "needs ckpt_v2/stage1-merged tokenizer")
class RMInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(str(TOK_DIR))

    def test_one_end_token_in_every_shape(self):
        from crllm.rm import rm_input_ids

        prompt = build_prompt("Is the sky green?")
        end = self.tok.convert_tokens_to_ids(IM_END)
        shapes = ["No.</think>\nNo, it's blue.", f"No.</think>\nNo, it's blue.{IM_END}",
                  f"No.</think>\nNo, it's blue.{IM_END}{EOT}", f"No.</think>\nNo, it's blue. {EOT}"]
        outs = [rm_input_ids(self.tok, prompt, c, 512) for c in shapes]
        self.assertTrue(all(o == outs[0] for o in outs))
        self.assertEqual(outs[0][-1], end)
        self.assertEqual(outs[0].count(end), prompt.count(IM_END) + 1)
        self.assertEqual(self.tok.decode(outs[0]), prompt + f"No.</think>\nNo, it's blue.{IM_END}")

    def test_truncation_keeps_prompt_and_end(self):
        from crllm.rm import rm_input_ids

        prompt = build_prompt("Count.")
        p = self.tok(prompt, add_special_tokens=False)["input_ids"]
        ids = rm_input_ids(self.tok, prompt, "one two " * 400 + "</think>\nDone.", len(p) + 40)
        self.assertEqual(len(ids), len(p) + 40)
        self.assertEqual(ids[: len(p)], p)
        self.assertTrue(self.tok.decode(ids).endswith(f"Done.{IM_END}"))

    def test_pad_token_differs_from_end(self):
        self.assertIsNotNone(self.tok.pad_token)
        self.assertNotEqual(self.tok.pad_token, IM_END)


class ConfigTest(unittest.TestCase):
    def test_debug_v2_stage3(self):
        cfg = load_config("debug_v2")
        self.assertEqual(cfg.model.reward, "ckpt_v2/stage1-merged")
        self.assertEqual(cfg.data.stage3_file, "prefs_v2.jsonl")
        self.assertEqual(cfg.data.stage3_k, 4)
        self.assertGreaterEqual(cfg.rm.min_accuracy, 0.7)
        self.assertEqual(cfg.data.stage2_file, "cai_revised_v2.jsonl")  # from debug_v2 itself
        self.assertEqual(cfg.data.stage1_file, "sft_think_v2.jsonl")


if __name__ == "__main__":
    unittest.main()
