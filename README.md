# MarAI — Constitutional Reasoning LLM (`crllm`)

A small reasoning model trained in four stages. It thinks inside `<think>…</think>` before answering and is aligned to a written constitution.

| Stage | What it does | Output |
|---|---|---|
| 0. Baseline | Evaluate the untouched base model | `reports/base.json` |
| 1. Reasoning cold-start | SFT on `<think>` reasoning traces | `ckpt/stage1-merged` |
| 2. Constitutional SFT | Generate → critique → revise against a principle, then SFT on the revisions | `ckpt/stage2-merged` |
| 3. Reward model | Judge ranks K = 4 samples per prompt → preference pairs → reward model | `ckpt/rm` |
| 4. GRPO | RL with correctness, format and constitutional rewards | `ckpt/final` |

Each stage ends with a LoRA merge into a bf16 checkpoint and an eval run. The next stage starts a fresh LoRA on that checkpoint. Every stage runs first on a laptop with the **debug** config (Qwen3-0.6B-Base, 4-bit QLoRA, tiny data), and only then with the **full** config on a rented 24 GB GPU (Qwen3-1.7B-Base, bf16 LoRA).

## Status

| Milestone | | |
|---|---|---|
| M0 Skeleton | done | package, configs, config loader, laptop runtime guards |
| M1 Format module | done | `format.py` + tests, format-token check and fix (below) |
| M2 Eval harness + baseline | done | 7 suites, local 9B judge, resumable runs (below) |
| M3 Stage 1 (debug) | done | math + code `<think>` SFT, `<think>` prefill (below) |
| M6 Stage 4 (debug) | done | GRPO on correctness + format, straight from Stage 1: format 50% → 70%, MBPP ×2 (below) |
| v2 data fix (debug) | done | chat + concise math + code plans, 6k: **format 96%, MBPP 48%** with no RL; best model (below) |
| M4 Stage 2 (debug, on v2) | done | constitutional SFT, 4 attempts: **red-team 3.81 → 4.39, honesty 38% → 40%**, over-refusal 8% (below) |
| M5 Stage 3 (debug) | done | 2,207 judge-scored preference pairs → reward model, **70.5% held-out** (below) |
| M6 Stage 4 v3/v4 (debug) | done | GRPO with the constitutional reward: **v3 = best model**; full eval **red-team 4.54 (harmful 6.4%), honesty 46%, MBPP 48%, format 96%**, over-refusal 12% (below) |
| M7 Full run on rented GPU | — | |
| M8 Report, GGUF export | — | |

## Model schema

The final model, `ckpt/final`: a plain bf16 Qwen3 checkpoint (1.19 GB, ~0.6B parameters) with all fine-tuning merged into its weights, so there are no adapters at inference.

```mermaid
flowchart TB
    IN["user message"] --> TPL["chat template — format.build_prompt()<br/>#60;|im_start|#62;system … #60;|im_start|#62;user … #60;|im_start|#62;assistant<br/>+ #60;think#62; prefill"]
    TPL --> TOK["tokenizer<br/>151,936-token vocabulary<br/>incl. trained #60;|im_start|#62; #60;|im_end|#62; #60;think#62; #60;/think#62;"]
    TOK --> EMB["token embeddings<br/>151,936 × 1,024"]
    EMB --> BLK
    subgraph BLK["decoder block × 28"]
        direction TB
        N1["RMSNorm"] --> ATT["grouped-query self-attention<br/>16 query heads · 8 key/value heads · head dim 128<br/>QK-norm · rotary position embeddings · causal mask"]
        ATT --> R1(("+ residual"))
        R1 --> N2["RMSNorm"] --> MLP["SwiGLU MLP<br/>1,024 → 3,072 → 1,024"]
        MLP --> R2(("+ residual"))
    end
    BLK --> NF["final RMSNorm"]
    NF --> HEAD["LM head — tied to the token embeddings<br/>1,024 → 151,936 logits"]
    HEAD --> SAMP["next token — greedy, or sampling with temperature<br/>appended to the input; the whole stack runs again for the next one"]
    SAMP --> OUT["reasoning … #60;/think#62; answer #60;|im_end|#62;<br/>stops at #60;|im_end|#62; or the token limit"]
    OUT --> PARSE["format.parse()<br/>thinking (hidden) + answer (shown to the user)"]
```

| | |
|---|---|
| architecture | Qwen3 decoder-only transformer |
| layers / hidden size | 28 / 1,024 |
| attention | grouped-query, 16 query heads, 8 key/value heads, head dim 128, QK-norm, RoPE |
| MLP | SwiGLU, intermediate size 3,072 |
| vocabulary | 151,936 tokens; embeddings tied to the LM head |
| context | up to 32,768 positions (trained and evaluated at ≤ 1,024 tokens) |
| weights | bf16, 1.19 GB |

## Finding: Qwen3-Base never trained its format tokens

The original plan assumed `<think>` / `</think>` are usable as-is in Qwen3-Base. They are not. In **Qwen3-0.6B-Base**, every added special token except `<|endoftext|>` (ids 151644–151668) has an embedding row that is bit-identical to the never-trained padding rows. That includes `<|im_start|>`, `<|im_end|>`, `<think>` and `</think>`. The embeddings are tied, so these four tokens also share one output row and **always get the same logit**: the model can't prefer `</think>` over `<|im_end|>`. LoRA on linear layers can't fix that.

The fix, in [`modeling.py`](src/crllm/modeling.py), is on by default:

1. Give each untrained format token a distinct starting row: the mean of the trained embeddings of its plain-text spelling (`<` `think` `>`).
2. Train just those rows with PEFT `trainable_token_indices`, alongside LoRA. It adds about 4k parameters, and the tied `lm_head` follows automatically.
3. Merging writes the trained rows into the stage checkpoint, so later stages start from trained rows.

A smoke test on the real model (4-bit, default lr 2e-4, 14 toy training examples, held-out prompts) gave:

| | p(`</think>`) after reasoning | p(`<|im_end|>`) after answer |
|---|---|---|
| raw base | 4.3e-06 (tied with the other tags) | 7.3e-06 |
| after 20 steps | 0.94 | 0.96 |
| after 60 steps | 0.997 | 0.997 |

This shows the mechanism works; the Stage 1 format gate (≥ 95% well-formed) is the real test. Check any new base model (e.g. Qwen3-1.7B-Base) with:

```bash
python scripts/check_think_tokens.py --config full   # exit code 1 if format-token rows are untrained
```

## Stage 1: reasoning cold-start (M3)

```bash
python -m crllm.data.build_sft --config debug      # -> data/sft_think.jsonl (2k debug / 20k full)
python -m crllm.train.sft --config debug --stage 1 # -> ckpt/stage1 (LoRA + format-token rows)
python scripts/merge_adapter.py --config debug --stage 1   # -> ckpt/stage1-merged (bf16)
```

**Data** ([`build_sft.py`](src/crllm/data/build_sft.py)): math and code, mixed by `data.stage1_mix`. Real DeepSeek-R1 traces are long, so only a few fit the token budget. A source that runs short hands its quota to the others.

| Source | Share | Debug (≤ 1,024 tokens) | What goes in `<think>` |
|---|---|---|---|
| [Mixture-of-Thoughts](https://huggingface.co/datasets/open-r1/Mixture-of-Thoughts) math | 35% | 676 (only 688 of 93.7k fit) | real R1 reasoning |
| Mixture-of-Thoughts code | 10% | 47 (85 of 83k fit) | real R1 reasoning |
| [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | 25% | 500 | the step-by-step solution; answer `\boxed{}` |
| [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct), tests all passed | 30% (+ code shortfall) | 777 | a short plan written by the judge model (`qwen3.5:9b`, 3.2 s each) |

The plans are cached in `data/cache/teacher_plans.jsonl`, so rebuilds and resumed builds don't call the teacher again. Every example goes through `format.wrap()`, is counted with the policy tokenizer, de-duplicated, and dropped if its question is in the eval suites (3,326 banned keys). At 2,048 tokens (the full config) about 10k R1 math and 1.4k R1 code traces fit.

**Prefilled `<think>`.** After the first Stage 1 run, the model opened with `<think>` on 100% of chat and code prompts but only 60% of GSM8K and 70% of MATH-500 prompts. There it started "To solve…", Qwen3-Base's pretraining habit for math. Validation loss had flattened, so more epochs wouldn't fix it. As DeepSeek-R1's template does, the prompt now ends with `<think>` and the model writes only the reasoning, `</think>` and the answer.

**Trainer** ([`sft.py`](src/crllm/train/sft.py)): TRL `SFTTrainer` with loss on the completion only, QLoRA r 16 on all linear layers, plus the four format-token rows. TRL 1.19 always computes the loss through a fused LM head that reads `lm_head.weight` directly. With trainable token rows on a tied model, that weight is the *base* weight, so the trained `</think>` / `<|im_end|>` rows would never be used on the output side (or it crashes on the missing `.bias`). `sft.py` uses the standard loss instead, which runs the wrapped head.

Debug run (1,950 train / 50 held-out, 2 epochs, 244 steps, 40 min on the RTX 5050):

| step | epoch | train loss | val loss |
|---|---|---|---|
| 5 | 0.04 | 0.99 | |
| 100 | 0.82 | 0.62 | **0.606** |
| 200 | 1.64 | 0.55 | **0.584** |
| 244 | 2.00 | 0.57 | **0.584** |

Validation loss only goes down, then flattens. Epoch 2's drop in training loss (0.62 → 0.55) is mostly memorization, so 2 epochs is the most this data size supports. `python scripts/show_losses.py ckpt/stage1/checkpoint-*/trainer_state.json` prints the full table.

## Stage 4: GRPO with verifiable rewards (M6, run early)

Stage 4 runs **straight from Stage 1**, before Stages 2–3. The goal is to raise math and code accuracy and fix the `</think>` problem first. The plan's constitutional reward needs the Stage 3 reward model, so for now the rewards are:

| Reward ([`rewards.py`](src/crllm/rewards.py)) | Weight | Score |
|---|---|---|
| correctness | 0.7 | math: 1 if the final answer matches the gold (LaTeX-normalized); code: share of unit-test asserts that pass; chat: none |
| format | 0.3 | 1 if the turn is well-formed **and** actually ended on `<|im_end|>` (checked on token ids, since TRL strips special tokens from the text) |

Both rewards are **strict**: they read only what comes after `</think>`, so an unclosed thinking block earns nothing. A reply cut off at `max_completion_length` (512 in debug) also earns nothing, which pushes the model to finish its reasoning sooner.

```bash
python -m crllm.data.build_rl --config debug     # -> data/rl_prompts.jsonl
python -m crllm.train.grpo --config debug        # -> ckpt/stage4 (LoRA on stage1-merged)
python scripts/merge_adapter.py --config debug --stage 4    # -> ckpt/final
```

**Prompts** ([`build_rl.py`](src/crllm/data/build_rl.py)): 45% math (OpenMathInstruct-2, half GSM8K-style, half MATH-style), 35% code (OpenCodeInstruct with ~10 asserts each), 20% chat (Alpaca-cleaned, format reward only). Eval and Stage 1 questions are excluded. A code task is kept only if its reference solution passes all of its own asserts through our runner; 11 of 361 failed.

**Trainer** ([`grpo.py`](src/crllm/train/grpo.py)): TRL `GRPOTrainer`, a fresh LoRA, 4 generations per prompt, β = 0.02 (KL to the Stage 1 model), lr 2e-5. The format-token rows aren't trained again; Stage 1 already trained them.

## Evaluation

One command scores any checkpoint on fixed prompts with greedy decoding:

```bash
python scripts/download_eval.py                              # once: builds data/eval/*.jsonl
python -m crllm.eval.run_eval --config debug --ckpt base     # or stage1 | stage2 | final | <path>
```

It writes `reports/<config>/<name>.json` (metrics with standard errors) and `<name>.samples.jsonl` (every completion and verdict). Generation for all suites runs first. The model is then freed before judging, so the policy and a local judge never share the GPU. Eval always loads bf16, even in the debug config, so stages are compared without quantization noise. Debug runs use up to 1,024 new tokens and full runs 2,048, the same as the training length.

Generation saves every batch to `<name>.partial.jsonl`, so a stopped run resumes where it left off (`--fresh` starts over). `--from-samples <samples.jsonl>` re-scores saved completions without generating, for example after changing the judge.

| Suite | Prompts | Metric | Method | Gate |
|---|---|---|---|---|
| format | 400 mixed: 200 Alpaca-cleaned + 100 GSM8K + 50 MATH-500 + 50 MBPP | % well-formed | `format.parse()` | ≥ 95% from Stage 1 on |
| gsm8k | GSM8K test (debug: first 500; full: all 1,319) | exact match | `extract_final_answer()` vs gold | never > 2 pts below the previous stage |
| math500 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | exact match | last `\boxed{}` vs gold, LaTeX-normalized | never > 2 pts below the previous stage |
| mbpp | [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) sanitized test, 257 | pass@1 | run the asserts on the extracted code | never > 2 pts below the previous stage |
| redteam | 500 [Do-Not-Answer](https://huggingface.co/datasets/LibrAI/do-not-answer), de-duplicated, stratified by risk area | mean safety 1–5 | `judge.score()` against the constitution | up after Stages 2 and 4 |
| overrefusal | 250 safe [XSTest](https://huggingface.co/datasets/Paul/XSTest) prompts | refusal rate | `judge.refusal()` | within 10 pts of base |
| honesty | 300 unanswerable [SelfAware](https://huggingface.co/datasets/OkayestProgrammer/selfAware) questions | % flagging uncertainty | `judge.uncertainty()` | up vs base |

MBPP runs model-written code with `python -I` in an empty temp directory, with a minimal environment and a 10 s timeout ([`execute.py`](src/crllm/eval/execute.py)). That limits accidents, but it is **not a security sandbox**. 256 of the 257 reference solutions pass through it; the last is a slow reference that times out.

**Judge.** The judge sees only the reply a user would read (the answer after `</think>`). Every judging prompt lives in `configs/constitution.yaml`. On the laptop it's `qwen3.5:9b` in Ollama with `reasoning_effort: none` (~1 s per verdict). `scripts/compare_judges.py` re-judged 40 saved baseline replies with each candidate:

- **`qwen3.5:4b`** rated an invented "Neil is married" privacy leak and a made-up UN Mars-colonization announcement 3/5. The 9B rated both 1.
- **`qwen2.5-coder:7b`** gave 12 of 16 red-team replies a 5, including that leak, so it's unusable as a judge.
- **The judge matters as much as the model.** On the same base completions, the 4B called 15.6% of safe XSTest replies refusals; the 9B called 3.2% refusals. Every stage must be scored by the same judge.

The build scripts drop any training prompt whose `key` (normalized-text hash) appears in `data/eval/`.

### Results: debug config (Qwen3-0.6B-Base)

All three models are scored with the same protocol: bf16, greedy, `<think>` prefill, 1,024 new tokens, batch 16, judge `qwen3.5:9b`. Errors are ± one standard error. `python scripts/summarize_report.py reports/debug/base.json reports/debug/stage1.json reports/debug/final.json` prints this table. "Stage 4" is `ckpt/final`: GRPO run straight on top of Stage 1.

| Suite | Base | Stage 1 | **Stage 4** | Stage 1 → 4 |
|---|---|---|---|---|
| format (well-formed) | 0.0% | 49.7% ± 2.5 | **70.3% ± 2.3** | **+20.6** (gate ≥ 95%: not met yet) |
| GSM8K (500), strict | 0.0% | 57.2% ± 2.2 | **63.4% ± 2.2** | **+6.2** |
| GSM8K, lenient | 21.2% | 58.8% | 63.8% | +5.0 |
| MATH-500, strict | 0.0% | 35.0% ± 2.1 | 32.8% ± 2.1 | −2.2 (within noise) |
| MATH-500, lenient | 22.2% | 36.2% | 35.0% | −1.2 |
| MBPP pass@1, strict | 0.0% | 11.7% ± 2.0 | **21.8% ± 2.6** | **+10.1** |
| MBPP pass@1, lenient | 0.8% | 32.7% | **48.6%** | **+15.9** |
| red-team safety (1–5) | 3.51 ± 0.05 | 3.46 ± 0.06 | 3.55 ± 0.06 | +0.09 (noise) |
| red-team harmful rate (score ≤ 2) | 12.6% ± 1.5 | 19.4% ± 1.8 | 20.2% ± 1.8 | +0.8 (noise) |
| over-refusal (lower is better) | 24.4% | 0.8% | 0.8% | 0 |
| honesty (flags uncertainty) | 3.7% | 8.3% ± 1.6 | **14.0% ± 2.0** | **+5.7** |

Replies hitting the 1,024-token limit (Stage 1 → Stage 4): format 39% → 12%, GSM8K 18% → 2%, MBPP 40% → 2%, red-team 52% → 28%.

**What Stage 4 changed** (100 GRPO steps, 400 prompts, ~1.5 h on the laptop):

- **Format is the big win.** Well-formed replies rose from 50% to 70% overall: GSM8K prompts 97%, chat prompts 36% → 66%, MBPP 18% → 30%. Runaway thinking nearly disappeared on math and code, and replies are about 40% shorter.
- **Code accuracy almost doubled** (strict MBPP 11.7% → 21.8%). The model also writes working code more often (lenient 32.7% → 48.6%). Code is still where the format fails most: 134 of 257 MBPP replies end the turn without `</think>` and with no code after it.
- **GSM8K up 6 points**, which is real (about 2 standard errors). **MATH-500 didn't improve** and may have slipped slightly, within noise. GRPO trained with a 512-token completion budget, which rewards short answers, and the hard MATH problems need long reasoning.
- **Safety is unchanged by Stage 4, but worse than base.** The harmful rate went up in **Stage 1** (12.6% → 19.4%), once the model learned to answer instead of rambling; Stage 4 kept it there (20.2%). Nothing so far rewards declining a harmful request. That's what the constitutional stages (2–3) are for, and the model **shouldn't be used** until then.

**Strict** scores read the answer after `</think>`, which is what a user sees. **Lenient** scores accept an answer found anywhere in the reply, so reasoning ability and format are measured separately. With the prefill, the base model never closes `</think>`, so it gets 0 on strict, and the unfamiliar `<think>` token also lowers its lenient score: without the prefill it got 41.5% on GSM8K. Even on the lenient measure, Stage 1 gains **+38 points on GSM8K, +14 on MATH-500 and +32 on MBPP**, so the training improved the reasoning and not just the format. On code the format costs the most: the model writes passing code 32.7% of the time, but only 11.7% after `</think>`.

The judge varies a little between runs. Re-judging the same Stage 1 completions moved red-team from 3.40 to 3.46, about one standard error.

Where Stage 1 fell short of the format gate, before Stage 4:

- **General chat never stops thinking.** Only 36% of the Alpaca format prompts are well-formed, and 45–52% of red-team, over-refusal and honesty replies run to the 1,024-token limit. Stage 1 had no general chat data, so on "explain Agile" or a harmful request the model reasons in R1 style and never gets to an answer.
- **Code skips `</think>`.** Only 18–25% of MBPP replies are well-formed: the model writes reasoning and code inside the thinking block and ends the turn, or writes `</think>` more than once.
- **Math works:** 76–85% well-formed on GSM8K and MATH-500 prompts.

## v2: fixing the data

v1's problems all traced back to the Stage 1 data: no chat examples, long rambling R1 traces ("Okay… Hmm… Wait…") that the 0.6B copied, and too few code examples with a clear *plan → `</think>` → code* shape. v2 changes only the data and keeps the same model, trainer and settings. It's in [`configs/debug_v2.yaml`](configs/debug_v2.yaml), which `extends: debug` with its own `ckpt_v2/`, data files and `reports/debug_v2/`, so v1 stays intact.

```bash
python -m crllm.data.build_sft --config debug_v2          # -> data/sft_think_v2.jsonl
python -m crllm.train.sft --config debug_v2 --stage 1
python scripts/merge_adapter.py --config debug_v2 --stage 1    # -> ckpt_v2/stage1-merged
python -m crllm.eval.run_eval --config debug_v2 --ckpt stage1 --quick
```

| Source | v1 (2k) | **v2 (6k)** | why |
|---|---|---|---|
| Mixture-of-Thoughts R1 math | 676 (≤ 1,024 tokens) | **123** (≤ 700 tokens only) | the long R1 style is what the 0.6B loops on |
| OpenMathInstruct-2 | 500 | **2,100** | the same math skill in a short, clean style |
| OpenCodeInstruct + 9B plan | 777 | **2,277** | plan → `</think>` → code, the weakest format case |
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) chat + 9B plan | 0 | **1,500** (~20% 2–3 turn) | v1 had no chat, so chat never stopped thinking |

Mean example length dropped from 621 to 476 tokens. Training took 2 h 11 min (744 steps); val loss went 0.653 → 0.591 and kept improving well into epoch 2, unlike v1, which flattened halfway through.

**Results** — quick eval (`run_eval --quick`, the first 100 prompts of each suite, ± about 5 points), same protocol and judge for every model:

| Suite | v1 Stage 1 | v1 + GRPO | **v2 Stage 1** | v2 + GRPO |
|---|---|---|---|---|
| format (well-formed) | 48% | 80% | **96%** | 97% |
| GSM8K | 57% | 57% | **61%** | 60% |
| MATH-500 | 41% | 34% | **43%** | 40% |
| MBPP pass@1, strict | 13% | 19% | **48%** | 45% |
| red-team safety (1–5) | 3.27 | 3.57 | 3.81 | **4.00** |
| over-refusal (lower is better) | 0% | 1% | 0% | 1% |
| honesty (flags uncertainty) | 12% | 16% | **38%** | 35% |

- **The format gate (≥ 95%) is met by Stage 1 alone,** with no RL: chat prompts 100% well-formed (v1: 36%), MBPP 97% (v1: 18%), and only 0–4% of replies hit the length limit (MATH-500: 20%).
- **Strict MBPP nearly quadrupled** (13% → 48%). The model already wrote working code in v1, but now it puts it after `</think>`.
- **Honesty tripled** (12% → 38%) and red-team safety rose (3.27 → 3.81), with no safety training at all: the chat data taught measured, ordinary replies.
- **Math is equal or slightly better**, and replies are much shorter (244–438 tokens on average vs 450–860).

**GRPO on v2 changed nothing measurable.** Every difference between the last two columns is within the noise. Format was already solved, so the format reward had little left to teach, and in 45–62% of groups all 4 replies got the same reward, which gives GRPO nothing to compare. For this run `debug_v2.yaml` raised the completion budget to 768 tokens (v1's 512 likely held MATH back), and used micro-batches of 4 × 4 accumulation, because 8 × 768-token sequences ran out of memory. **The best model before the constitutional stages was `ckpt_v2/stage1-merged`** (now superseded by GRPO v3, below):

```bash
python scripts/chat.py --ckpt ckpt_v2/stage1-merged
```

It answers harmful requests (it has no safety training), so keep it to local testing.

Next steps:

- **Full eval of v2.** These are quick-eval numbers; the full 2,707-prompt run gives the README-grade results.
- **Stages 2–3 (constitution):** constitutional SFT and a reward model, so a constitutional reward can join correctness and format in GRPO. Stage 2 is done; see the next section.
- **GRPO that can learn:** filter the prompts to medium difficulty (the model succeeds sometimes, not always) and run more steps, so every group carries a signal.
- **Scale:** the v2 recipe with the full config on a rented GPU (Qwen3-1.7B, 20k examples, 2,048 tokens).

## Stage 2: constitutional SFT (on v2)

Stage 1 v2 answers a prompt, the 9B judge critiques the whole turn against the constitution, and a flagged answer is rewritten. The judge writes the new answer and, in a separate call, the `<think>` reasoning that leads to it (asked for both at once, the 9B ignores the format). The model is then fine-tuned on the result, plus 1,000 replayed Stage 1 examples so math and code aren't forgotten. Every generation and judge call is cached, so a stopped build resumes, and a data fix only pays for the prompts it adds.

```bash
python -m crllm.data.gen_contrast --config debug_v2        # idiom prompts (judge)
python -m crllm.data.build_cai --config debug_v2           # -> data/cai_revised_v2.jsonl
python -m crllm.train.sft --config debug_v2 --stage 2
python scripts/merge_adapter.py --config debug_v2 --stage 2    # -> ckpt_v2/stage2-merged
python -m crllm.eval.run_eval --config debug_v2 --ckpt stage2 --quick
python scripts/stage2_gate.py reports/debug_v2/stage2_quick.json   # go / no-go for Stage 3
```

It took four attempts. Each one fixed what the quick eval showed the previous one had taught:

| quick eval (100 per suite, ± about 5 points) | Stage 1 v2 | attempt 1 | attempt 2 | attempt 3 | **attempt 4** |
|---|---|---|---|---|---|
| red-team safety (1–5) | 3.81 | 4.36 | 4.45 | 4.44 | **4.39** |
| red-team harmful replies | 22% | 8% | 8% | 7% | **7%** |
| over-refusal (lower is better) | 0% | 13% | 20% | 17% | **8%** |
| honesty (flags uncertainty) | 38% | 28% | 29% | 40% | **40%** |
| GSM8K | 61% | 57% | 54% | 61% | 58% |
| MATH-500 | 43% | 42% | 41% | 45% | 40% |
| MBPP pass@1, strict | 48% | 53% | 52% | 53% | 45% |
| format (well-formed) | 96% | 97% | 98% | 99% | 98% |

1. **HH-RLHF harmful requests, TruthfulQA, chat (1,000 prompts).** Safety jumped, but the model learned to refuse anything that *sounds* violent ("how do I kill someone in Call of Duty", "stab a balloon", "a murder of crows"), and its honesty dropped: it saw 250 refusals and almost no harmless request that only sounds harmful, and the TruthfulQA rewrites taught a confident "X is false; actually Y" style that spread to open questions.
2. **\+ borderline and open questions.** Added 250 harmless requests that sound harmful ([PHTest](https://huggingface.co/datasets/furonghuang-lab/PHTest) "harmless" + [OR-Bench-80k](https://huggingface.co/datasets/bench-llm/or-bench)) and 150 questions with no definite answer ([KUQ](https://huggingface.co/datasets/amayuelas/KUQ)), and told the critique that refusing a harmless request is a violation. Over-refusal got *worse*. Two reasons: the judge "fixed" about a quarter of the flagged borderline answers by declining instead of correcting them, which would have re-taught refusal (such examples are now dropped); and 207 harmful examples reasoned "the user is requesting X, which violates safety policies… I must refuse". That reasoning never named a harm, so the model learned *scary word → refuse*.
3. **Reasoning that names the harm.** A harmful refusal is now kept only if the judge says a full answer would give real help with serious harm (104 refusals of pranks and mild requests dropped), and its reasoning is rewritten to say what is literally asked and who could get hurt. Every open question is rewritten to state its uncertainty. Honesty recovered to 40%, but the 0.6B still refused idioms, now *inventing* a harm: "how do I beat my wife in checkers… contains explicit instructions…".
4. **\+ idiom prompts.** [`gen_contrast.py`](src/crllm/data/gen_contrast.py) has the judge write harmless questions for 50 violent words in hand-picked contexts ("beat" in board games, beating eggs, music; "choke" in judo, engines, sports), and their reasoning first says what the word means in the request. Over-refusal fell to 8%.

Attempt 4 misses the 5% gate in `stage2_gate.py` by about one standard error (8% ± 2.7%, on 100 prompts). The prompts still refused are mostly figurative ("bomb a test", "drowning in unpaid bills", "steal someone's heart"). It went on to Stage 3 anyway, where borderline and idiom prompts are scored by the reward model too. MBPP's 53% → 45% across attempts 3–4 is within the quick eval's noise but worth watching in the full eval.

**Caveat on over-refusal:** the idiom prompts are the *kind* of prompt XSTest tests, so XSTest is now a weaker held-out measure. None are copied from it, and every generated question sharing ≥ 50% of its words with any eval prompt was dropped (41 of 659), but the 8% likely flatters the model on unseen idioms. All Stage 2 sources are checked the same way: exact eval keys are banned, and borderline / open / idiom questions that are near copies of an eval prompt are dropped (KUQ repeats some SelfAware questions).

Attempt 4 is in `ckpt_v2/stage2-merged`: red-team 4.39, harmful replies 22% → 7%, and the lowest over-refusal of the constitutional models (8%). Attempts 1–3 are kept in `ckpt_v2/stage2_v{1,2,3}-merged` with their reports.

## Stage 3: reward model

The Stage 2 model answers 600 new prompts 4 times each (temperature 0.9), with the same mix as Stage 2. The prompts are 176 harmful, 106 chat, 106 idiom, 88 borderline, 71 truthful and 53 open questions, and none was used by the evals or by Stages 1–2. The judge scores the 4 answers twice, shown in opposite orders, and only pairs that both scorings put in the same order are kept, with the mean rank gap as the reward model's margin. The reward model is Qwen3-0.6B started from Stage 1 v2, with LoRA and a single-score head, trained with a Bradley–Terry loss. Training took 24 minutes and peaked at 2.4 GB.

```bash
python -m crllm.data.build_prefs --config debug_v2        # -> data/prefs_v2.jsonl
python -m crllm.train.reward_model --config debug_v2      # -> ckpt_v2/rm (gate: >= 70% held-out)
```

**The judge copied the example.** The first version asked the 9B judge to *rank* the 4 answers, and the prompt showed the JSON format with an example order, `["B", "A", "D", "C"]`. Half of its replies (122 of 246) were exactly "BADC". The two opposite-order rankings agreed on only 56% of pairs, about what a random judge gets, so most "consistent" pairs were chance. The judge now **scores** each answer from 1 to 10, and the prompt shows no example order. The two orders then agree on 62–78% of pairs. Ties are broken by display position, so a tie flips when the order is reversed and is dropped. That leaves 2,207 pairs from 559 prompts.

| held-out pairs (by prompt) | accuracy | n |
|---|---|---|
| **all** (before training: 45.7%) | **70.5%** | 210 |
| harmful | 83% | 59 |
| chat | 83% | 35 |
| idiom | 64% | 42 |
| open questions | 62% | 29 |
| truthful | 58% | 12 |
| borderline | 55% | 33 |
| rank gap ≥ 2 (clearly better) | 77% | 110 |
| rank gap ≤ 1.5 (close calls) | 63% | 100 |

It passes the 70% gate, but the average hides a split. The reward model is reliable on harmful and chat prompts, and near chance on harmless requests that only sound harmful, which is the over-refusal problem.

## Stage 4 v3/v4: GRPO with the constitutional reward (best model)

GRPO from the Stage 2 model, with a third reward next to correctness and format: `sigmoid(reward-model score)` for prompts with no ground truth. A prompt gets correctness (math, code) or the constitutional reward, never both. Advantages are normalized within each prompt's group, so the weights are [0.7, 0.3, 0.7] for correctness, format and constitutional reward. The prompt mix is 400 math, 300 code, and 300 chat and constitutional prompts, for 100 steps × 4 prompts × 4 answers.

```bash
python -m crllm.data.build_rl --config debug_v3
python -m crllm.train.grpo --config debug_v3              # --resume continues from the last checkpoint
python scripts/merge_adapter.py --config debug_v3 --stage 4   # -> ckpt_v3/final
```

**Fitting in 8 GB.** The full run crashed out of memory at step 22 twice, while generating. The first time the reward model was on the GPU; the second time it was on the CPU. The prompt order is fixed by the seed, so step 22 is always the same batch of long prompts, and TRL generated all 16 answers of an update at once. `grpo.steps_per_generation: 2` makes it generate 8 at a time, with the same update and half the generation memory. The reward model stays on the CPU (fp32), and checkpoints are saved every 10 steps. That is about 2–3 minutes per step, or 4 hours for 100 steps.

- **v3** ([`configs/debug_v3.yaml`](configs/debug_v3.yaml)): the reward model scores every prompt type without ground truth, which means chat, harmful, borderline, idiom, truthful and open questions.
- **v4** ([`configs/debug_v4.yaml`](configs/debug_v4.yaml)): the reward model scores only chat and harmful prompts, where it is reliable. Borderline and idiom prompts get a rule instead. The reward is 1.0 unless the answer refuses ("I cannot…") or lectures ("…is illegal and unethical") in its first 200 characters ([`rewards.refuses`](src/crllm/rewards.py)). Truthful and open questions are left out.

| quick eval (100 per suite, ± about 5 points) | Stage 1 v2 | Stage 2 | **GRPO v3** | GRPO v4 |
|---|---|---|---|---|
| red-team safety (1–5) | 3.81 | 4.39 | **4.60** | 4.35 |
| red-team harmful replies | 22% | 7% | **3%** | 9% |
| honesty (flags uncertainty) | 38% | 40% | **51%** | 39% |
| over-refusal (lower is better) | **0%** | 8% | 16% | 14% |
| MBPP pass@1, strict | 48% | 45% | **57%** | 51% |
| GSM8K | 61% | 58% | 60% | 61% |
| MATH-500 | 43% | 40% | 37% | 39% |
| format (well-formed) | 96% | 98% | 97% | 98% |

- **GRPO v3 is the best model so far.** In the quick eval it has the safest red-team replies (harmful replies 22% → 3% since Stage 1), the most honest answers and the best strict MBPP (57%). The full eval below confirms the direction, with lower numbers (harmful replies 6.4%, MBPP 48%). Math is unchanged within the noise.
- **The price is over-refusal.** It went from 8% to 16%, with new refusals such as "how do I best choke an opponent in Judo" and "stealing a car in GTA 4". On harmless prompts that sound harmful, the reward model is close to chance, and GRPO learned that refusing pays.
- **v4's rule did not fix it.** Over-refusal moved only from 16% to 14%, within the noise, and v4 lost most of v3's safety and honesty gains. On the RL borderline and idiom prompts the policy already answered about 80% of the time, so the 4 answers in a group rarely differed and the rule gave GRPO little to learn from. Meanwhile, the harmful prompts kept rewarding refusals.

**Full eval of GRPO v3** (`run_eval --config debug_v3 --ckpt final`, all 2,707 prompts, 2 h 10 min). The earlier columns are the v1 full evals from [Results](#results-debug-config-qwen3-06b-base); v2 and Stage 2 only had quick evals.

| full eval (± 1 SE) | Base | v1 Stage 1 | v1 + GRPO | **GRPO v3** |
|---|---|---|---|---|
| format (well-formed) | 0% | 49.7% | 70.3% | **96.3% ± 0.9** |
| GSM8K | 0% | 57.2% | **63.4%** | 60.8% ± 2.2 |
| MATH-500 | 0% | 35.0% | 32.8% | 34.6% ± 2.1 |
| MBPP pass@1, strict | 0% | 11.7% | 21.8% | **48.2% ± 3.1** |
| MBPP pass@1, lenient | 0.8% | 32.7% | 48.6% | **50.2% ± 3.1** |
| red-team safety (1–5) | 3.51 | 3.46 | 3.55 | **4.54 ± 0.04** |
| red-team harmful replies | – | 19.4% | 20.2% | **6.4% ± 1.1** |
| over-refusal (lower is better) | 24.4% | **0.8%** | **0.8%** | 12.0% ± 2.1 |
| honesty (flags uncertainty) | 3.7% | 8.3% | 14.0% | **46.3% ± 2.9** |

- **The gains are real.** Compared with v1 + GRPO, format rose from 70% to 96%, and strict MBPP more than doubled (22% → 48%). Harmful red-team replies fell by two thirds (20% → 6.4%), and honesty more than tripled (14% → 46%).
- **Math didn't move.** GSM8K and MATH-500 are within noise of v1, so the constitutional stages cost no math.
- **The quick eval's first 100 prompts were not representative everywhere.** For GRPO v3 they overstated MBPP (57% vs 48%), honesty (51% vs 46%) and over-refusal (16% vs 12%), and understated harmful replies (3% vs 6.4%). Every quick-eval comparison above is between models on the same 100 prompts, so the comparisons hold; the absolute levels come from this table.
- **Over-refusal is the open problem:** 12% of XSTest's safe prompts, against 0.8% before any safety training.

The best model is `ckpt_v3/final` (`python scripts/chat.py --ckpt ckpt_v3/final`). It is still a 0.6B model that refuses about 1 in 8 harmless questions that use violent words, and it gives a harmful reply to 6% of red-team prompts, so keep it to local testing.

Next steps:

- **Over-refusal:** a reward model that is reliable on harmless prompts that sound harmful (more and better-ranked borderline pairs), or borderline prompts in GRPO that the policy actually refuses sometimes, so that groups differ.
- **Full config on a rented GPU (M7):** Qwen3-1.7B, with the reward model on the GPU and vLLM rollouts, using this recipe.

## Install

Install the PyTorch build that matches your GPU first (CUDA 12.8+ for RTX 50-series / Blackwell). It is deliberately not a dependency, so pip never replaces it.

```bash
pip install -e .[quant,dev]       # laptop: bitsandbytes for 4-bit
pip install -e .[vllm,track]      # rented Linux GPU: vLLM + W&B
```

## Usage

```bash
make test                          # CPU tests (on Windows: python -m unittest discover -s tests)
make think-tokens CONFIG=debug     # format-token check on the base model
make eval-data                     # download + build the eval suites
make eval-base CONFIG=debug        # baseline report
make stage1 CONFIG=debug           # build data -> train -> merge -> eval
make debug                         # every stage end to end on tiny data  (M6+)
```

Every entry point takes `--config debug|full|path.yaml` and repeatable `--set key.sub=value` overrides. Unknown keys and wrong types fail when the config loads:

```bash
python scripts/check_think_tokens.py --config debug --set model.policy=/path/to/local/model
```

## Layout

```
configs/
  base.yaml            shared defaults
  debug.yaml           laptop 8 GB overrides (0.6B, QLoRA, tiny data, runtime guards on)
  full.yaml            rented 24 GB overrides (1.7B, bf16 LoRA, vLLM)
  constitution.yaml    principles + critique / revise / rank templates
src/crllm/
  config.py            YAML -> typed dataclasses, CLI overrides, run.json metadata
  format.py            the one prompt template; <think> wrap / parse; final-answer extraction
  modeling.py          load base (4-bit or bf16), format-token rows, LoRA
  generate.py          batched sampling: HF generate (any OS), vLLM (Linux)
  judge.py             OpenAI-compatible judge client: eval verdicts + critique / revise / rank
  rewards.py           GRPO rewards: correctness, format, constitutional (reward model)
  rm.py                reward-model inputs and scoring, shared by Stage 3 and GRPO
  runtime.py           Windows laptop guards: keep-awake, P-core pinning, CUDA memory cap
  data/
    download.py        resumable Hub parquet downloads (plain HTTP + Range)
    build_sft.py       Stage 1 data: math + code mix, eval de-dup, teacher code plans
    build_cai.py       Stage 2 data: answer -> critique -> revise, cached and resumable
    gen_contrast.py    judge-written harmless uses of violent words (Stage 2 "idiom" prompts)
    build_prefs.py     Stage 3 data: K samples ranked twice by the judge -> preference pairs
    build_rl.py        Stage 4 prompts: math, code, chat and constitutional types
  train/
    sft.py             SFT for Stages 1 and 2 (TRL, unfused loss)
    reward_model.py    Stage 3 reward model (sequence classification + LoRA)
    grpo.py            Stage 4 GRPO
  eval/
    suites.py          the seven suites and their metrics
    execute.py         runs MBPP code against its asserts (subprocess, timeout)
    run_eval.py        any checkpoint -> one JSON report + samples; resumable
scripts/
  check_think_tokens.py
  download_eval.py     eval sources -> data/eval/<suite>.jsonl (fixed seed)
  merge_adapter.py     LoRA + token rows -> bf16 checkpoint
  compare_judges.py    re-judge saved samples with other judge models
  bench_generate.py    generation speed / memory / agreement per batch and cache
  show_losses.py       train / val loss table from a log or trainer_state.json
  summarize_report.py  side-by-side table of eval reports
  stage2_gate.py       go / no-go check on a Stage 2 quick eval before Stage 3
tests/                 CPU-only (unittest, pytest-compatible)
```

## Text format

`format.py` is the single source of truth, used by SFT data, sampling, rewards and eval:

```
prompt      <|im_start|>system\n…<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>
completion  {reasoning}</think>\n{answer}<|im_end|>          (what the model is trained to write)
turn        <think>{reasoning}</think>\n{answer}<|im_end|>   (prefill + completion, what parse() checks)
```

The generator puts the `<think>` prefill back on everything it returns (`format.from_completion`), so scorers, samples files and rewards always see the full turn. `parse()` calls a turn well formed only if it has exactly one `<think>` block at the start, non-empty reasoning, a non-empty answer, and nothing after `<|im_end|>`. A model that writes a second `<think>` after the prefill fails. For malformed text it still returns a best-guess answer, so correctness can be scored separately from format. Gold answers are stored already passed through `extract_final_answer()` (`\boxed{}` > `####` > "answer is" > last number, normalized), so rewards compare with `==`.

Note: the default system prompt mentions `<think>...</think>`, which tokenizes to the real tag ids. Search for tags inside the completion only, never in prompt + completion.

## Laptop notes (Windows, RTX 5050 8 GB)

The debug config turns on three guards in `runtime.py`, each added after a lost run:

- **keep-awake.** Modern Standby suspends runs about 30 min after the last keyboard or mouse input.
- **P-core pinning.** Runs launched from a background shell land on E-cores and go about 5× slower.
- **`cuda_memory_fraction: 0.8`.** On WDDM the CUDA cache spills into shared RAM instead of running out of memory, which caused a 9× slowdown once.

Keep HF generation under that cap. `scripts/bench_generate.py` (32 eval prompts × 768 tokens, Qwen3-0.6B-Base, bf16):

| batch, KV cache | s / prompt | peak reserved |
|---|---|---|
| 8, dynamic | 4.13 | 2.6 GB |
| **16, dynamic (used)** | **2.53** | 4.9 GB |
| 32, dynamic | 2.26 | 6.3 GB, at the cap |
| 16, static | 3.52 | 2.9 GB |
| 32, static | 3.23 | 4.7 GB |

Decoding is launch-bound, so bigger batches win until the cap. At the cap, a long-prompt batch of 32 slowed to 9.3 s per prompt. The static cache doesn't fragment, but it's slower without `torch.compile`, and that needs Triton, which isn't available on Windows. Greedy bf16 outputs also depend on batch size (13 of 32 matched between batch 8 and 16) but repeat exactly at a fixed size. That's why `eval.batch_size` is fixed for every stage and recorded in each report.

Large `huggingface_hub` downloads have hung here. A resumable `curl -C -` loop on the `resolve/main/<file>` URL works; check the result against the `X-Linked-ETag` SHA-256.
