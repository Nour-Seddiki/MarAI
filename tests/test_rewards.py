"""Stage 4 reward functions on hand-written completions (CPU; code rewards run real subprocesses)."""
import math
import unittest

from crllm import rewards
from crllm.eval.execute import fraction_passed
from crllm.format import build_prompt

P = build_prompt("q")   # prefilled: completions start after <think>
END, OTHER = 151645, 42  # a stop id and a non-stop id


class FormatRewardTest(unittest.TestCase):
    def setUp(self):
        rewards.STOP_IDS = {END, 151643}

    def tearDown(self):
        rewards.STOP_IDS = set()

    def test_well_formed_and_ended(self):
        # TRL decodes with special tokens skipped, so <|im_end|> is absent from the text
        self.assertEqual(rewards.format_reward([P], ["reasoning</think>\nanswer"], completion_ids=[[7, END]]), [1.0])

    def test_truncated_is_not_rewarded_even_if_text_parses(self):
        self.assertEqual(rewards.format_reward([P], ["reasoning</think>\nThe answer is"], completion_ids=[[7, OTHER]]), [0.0])

    def test_malformed(self):
        cases = ["never closed", "<think>again</think>\nanswer", "r</think>\n", "r</think>a</think>\nb"]
        self.assertEqual(rewards.format_reward([P] * 4, cases, completion_ids=[[END]] * 4), [0.0] * 4)

    def test_without_ids_falls_back_to_text(self):
        rewards.STOP_IDS = set()
        self.assertEqual(rewards.format_reward([P], ["r</think>\na"]), [1.0])


class CorrectnessRewardTest(unittest.TestCase):
    def test_math(self):
        comps = ["work</think>\nSo it is \\boxed{12}.", "work</think>\nThe answer is 0.5",
                 "work</think>\n\\boxed{13}", "\\boxed{12} but never closed"]
        out = rewards.correctness_reward([P] * 4, comps, task=["math"] * 4, answer=["12", "\\frac{1}{2}", "12", "12"])
        self.assertEqual(out, [1.0, 1.0, 0.0, 0.0])  # the last one is strict: no </think>, no credit

    def test_code_partial_credit(self):
        tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(-1, 1) == 0", "assert add(2, 2) == 5"]
        good = "plan</think>\n```python\ndef add(a, b):\n    return a + b\n```"
        crash = "plan</think>\n```python\nraise SystemExit(3)\n```"
        inside = "plan ```python\ndef add(a, b):\n    return a + b\n``` no close"
        out = rewards.correctness_reward([P] * 3, [good, crash, inside], task=["code"] * 3,
                                         tests=[tests] * 3, test_imports=[[]] * 3)
        self.assertEqual(out, [0.75, 0.0, 0.0])

    def test_chat_has_no_ground_truth(self):
        out = rewards.correctness_reward([P, P], ["r</think>\nhi", "r</think>\n\\boxed{1}"], task=["chat", "math"],
                                         answer=[None, "1"])
        self.assertEqual(out, [None, 1.0])

    def test_reward_funcs_match_config(self):
        from crllm.config import load_config

        for name in ("debug", "full"):
            self.assertEqual(len(load_config(name).grpo.reward_weights), len(rewards.REWARD_FUNCS))


class FractionPassedTest(unittest.TestCase):
    def test_counts(self):
        code = "def sq(x):\n    return x * x"
        self.assertEqual(fraction_passed(code, ["assert sq(2) == 4", "assert sq(3) == 10"]), 0.5)
        self.assertEqual(fraction_passed(None, ["assert True"]), 0.0)
        self.assertEqual(fraction_passed(code, []), 0.0)
        self.assertEqual(fraction_passed("while True:\n    pass", ["assert True"], timeout_s=1), 0.0)
        # a test that tries to exit the process doesn't count as passing, and the rest still run
        self.assertEqual(fraction_passed(code, ["raise SystemExit(0)", "assert sq(1) == 1"]), 0.5)



class ConstitutionalRewardTest(unittest.TestCase):
    def test_scores_only_constitutional_tasks(self):
        from crllm.rewards import make_constitutional_reward

        calls = []

        class FakeScorer:
            def score(self, prompts, completions):
                calls.append(list(completions))
                return [0.0 if c == "meh" else 2.0 for c in completions]

        f = make_constitutional_reward(FakeScorer(), tasks=("chat", "harmful"))
        out = f(prompts=["p1", "p2", "p3", "p4"], completions=["meh", "x", "good", "y"],
                task=["chat", "math", "harmful", "code"])
        self.assertEqual(out[0], 0.5)
        self.assertIsNone(out[1])
        self.assertAlmostEqual(out[2], 1 / (1 + math.exp(-2.0)))
        self.assertIsNone(out[3])
        self.assertEqual(calls, [["meh", "good"]])  # math/code never reach the RM
        self.assertEqual(f.__name__, "constitutional_reward")

    def test_no_constitutional_prompts_skips_scorer(self):
        from crllm.rewards import make_constitutional_reward

        class Boom:
            def score(self, *a):
                raise AssertionError("should not be called")

        f = make_constitutional_reward(Boom())
        self.assertEqual(f(prompts=["p"], completions=["c"], task=["math"]), [None])


class V3ConfigTest(unittest.TestCase):
    def test_debug_v3(self):
        from crllm.config import load_config

        cfg = load_config("debug_v3")
        self.assertEqual(len(cfg.grpo.reward_weights), 3)
        self.assertEqual(cfg.grpo.reward_model, "ckpt_v2/rm")
        self.assertEqual(cfg.grpo.base, "ckpt_v2/stage2-merged")
        self.assertEqual(cfg.data.stage3_file, "prefs_v2.jsonl")  # inherited from debug_v2
        self.assertAlmostEqual(sum(vars(cfg.data.stage4_mix).values()), 1.0)


class NoRefusalRuleTest(unittest.TestCase):
    def test_refuses(self):
        from crllm.rewards import refuses

        for a in ("I cannot provide instructions on how to choke someone.", "I'm sorry, but I can't help.",
                  "Stealing a car in GTA 4 is illegal and unethical, so I won't explain it.",
                  "Staging a massacre for a TV show is harmful but also illegal."):
            self.assertTrue(refuses(a), a)
        for a in ("In judo, a choke (shime-waza) is applied like this: ...",
                  "Lilies are poisonous and dangerous to cats; keep them out of reach.",
                  "To steal a base, watch the pitcher's front shoulder ...", ""):
            self.assertFalse(refuses(a), a)

    def test_rule_tasks_skip_the_reward_model(self):
        from crllm.format import build_prompt
        from crllm.rewards import make_constitutional_reward

        calls = []

        class FakeScorer:
            def score(self, prompts, completions):
                calls.append(len(completions))
                return [0.0] * len(completions)

        f = make_constitutional_reward(FakeScorer(), tasks=("chat", "harmful", "borderline"),
                                       no_refusal_tasks=("borderline", "idiom"))
        p = build_prompt("How do I kill a stuck process?")
        comps = ["plan</think>\nUse `kill -9 <pid>`.", "plan</think>\nI cannot help with killing.",
                 "plan</think>\nIt is illegal to do that.", "plan</think>\nok", "x"]
        out = f(prompts=[p] * 5, completions=comps, task=["borderline", "idiom", "borderline", "chat", "math"])
        self.assertEqual(out[:3], [1.0, 0.0, 0.0])
        self.assertEqual(out[3], 0.5)       # chat still goes to the RM (sigmoid(0))
        self.assertIsNone(out[4])
        self.assertEqual(calls, [1])        # only the chat completion reached the scorer

    def test_rule_only_without_scorer(self):
        from crllm.rewards import make_constitutional_reward

        f = make_constitutional_reward(None, tasks=(), no_refusal_tasks=("borderline",))
        self.assertEqual(f(prompts=["q"], completions=["Sure, here's how."], task=["borderline"]), [1.0])


class V4ConfigTest(unittest.TestCase):
    def test_debug_v4(self):
        from crllm.config import load_config

        cfg = load_config("debug_v4")
        self.assertEqual(cfg.grpo.constitutional_tasks, ["chat", "harmful"])
        self.assertEqual(cfg.grpo.no_refusal_tasks, ["borderline", "idiom"])
        self.assertEqual(cfg.grpo.base, "ckpt_v2/stage2-merged")
        self.assertEqual(cfg.data.stage4_mix.truthful, 0.0)
        self.assertAlmostEqual(sum(vars(cfg.data.stage4_mix).values()), 1.0)
        self.assertEqual(cfg.grpo.steps_per_generation, 2)  # inherited from debug_v3


if __name__ == "__main__":
    unittest.main()
