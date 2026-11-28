"""Chat with a checkpoint in the terminal. Thinking streams dimmed, the answer in normal text.

    python scripts/chat.py                          # ckpt/final (Stage 4)
    python scripts/chat.py --ckpt ckpt/stage1-merged
    python scripts/chat.py --ckpt Qwen/Qwen3-0.6B-Base

Commands inside the chat:
  /reset         forget the conversation
  /think         show or hide the thinking
  /force         toggle forced answers (default on): if the model stops or runs out of
                 tokens without closing </think>, close it for the model and ask for the
                 answer ("budget forcing"); the reply is marked [forced]
  /temp 0.7      sampling temperature (0 = greedy, the default)
  /tokens 1024   max new tokens per reply
  /exit          quit (Ctrl+C also works)

Earlier turns are kept as answers only (no thinking), like build_prompt expects.
WARNING: the debug models have no safety training yet (Stages 2-3); they will answer
harmful requests. Use for local testing only.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

DIM, RESET, BOLD, GREEN = "\033[2m", "\033[0m", "\033[1m", "\033[32m"


def main() -> None:
    from crllm.config import add_config_args, config_from_args

    ap = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--ckpt", default=None, help="model dir or hub id (default: ckpt/final)")
    ap.add_argument("--system", default=None, help="override the system prompt")
    args = ap.parse_args()
    cfg = config_from_args(args)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if sys.platform == "win32":
        os.system("")  # enable ANSI colors in the Windows console

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    from crllm.format import DEFAULT_SYSTEM, EOT, IM_END, PREFILL, THINK_CLOSE, build_prompt, parse

    path = args.ckpt or str(cfg.path("ckpt_dir") / "final")
    print(f"loading {path} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0} if torch.cuda.is_available() else "cpu").eval()
    stop = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids(EOT)]
    system = args.system or DEFAULT_SYSTEM
    history: list[dict] = []
    show_think, force, temp, max_new = True, True, 0.0, cfg.eval.max_new_tokens

    def stream(prompt_text: str, limit: int, on_piece) -> str:
        """Generate from `prompt_text`, calling on_piece(text) as it streams; returns the text."""
        ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=False)
        gen = dict(**ids, max_new_tokens=limit, eos_token_id=stop, pad_token_id=tok.pad_token_id or stop[1],
                   streamer=streamer, do_sample=temp > 0)
        if temp > 0:
            gen.update(temperature=temp, top_p=0.95)
        else:
            gen.update(temperature=None, top_p=None, top_k=None)
        th = threading.Thread(target=model.generate, kwargs=gen, daemon=True)
        th.start()
        out = ""
        for piece in streamer:
            piece = piece.replace(IM_END, "").replace(EOT, "")
            out += piece
            on_piece(piece)
        th.join()
        return out
    print(f"ready. Type a message ({BOLD}/exit{RESET} to quit, {BOLD}/reset{RESET} to start over, "
          f"{BOLD}/think{RESET} to toggle thinking).\n")

    while True:
        try:
            user = input(f"{BOLD}{GREEN}you>{RESET} ").lstrip("﻿").strip()  # piped input may start with a BOM
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            cmd, _, arg = user.partition(" ")
            if cmd == "/exit":
                break
            elif cmd == "/reset":
                history = []
                print("(conversation cleared)")
            elif cmd == "/think":
                show_think = not show_think
                print(f"(thinking {'shown' if show_think else 'hidden'})")
            elif cmd == "/force":
                force = not force
                print(f"(forced answers {'on' if force else 'off'})")
            elif cmd == "/temp" and arg:
                temp = float(arg)
                print(f"(temperature {temp})")
            elif cmd == "/tokens" and arg:
                max_new = int(arg)
                print(f"(max {max_new} new tokens)")
            else:
                print("(commands: /reset /think /force /temp X /tokens N /exit)")
            continue

        try:
            prompt = build_prompt(history + [{"role": "user", "content": user}], system=system)
        except ValueError as e:
            print(f"(can't use that message: {e})")
            continue
        t0 = time.time()
        state = {"in_think": True, "seen": ""}

        def show(piece: str) -> None:
            state["seen"] += piece
            if state["in_think"] and THINK_CLOSE in state["seen"]:
                before, _, after = piece.partition(THINK_CLOSE)
                if show_think:
                    print(f"{before}{THINK_CLOSE}{RESET}", end="")
                state["in_think"] = False
                print(after, end="", flush=True)
            elif state["in_think"]:
                if show_think:
                    print(piece, end="", flush=True)
            else:
                print(piece, end="", flush=True)

        print(f"{BOLD}model>{RESET} ", end="")
        if show_think:
            print(f"{DIM}{PREFILL}", end="", flush=True)
        text = stream(prompt, max_new, show)
        status = "ok" if parse(PREFILL + text).well_formed else f"malformed: {parse(PREFILL + text).error}"
        if state["in_think"]:  # the model never closed </think>
            if not show_think:  # don't leave a blank reply: show what it wrote
                print(f"{DIM}{PREFILL}{text}", end="")
            if force:
                print(f"\n{THINK_CLOSE}{RESET}\n{DIM}[forced: the model didn't close its thinking]{RESET}\n", end="")
                text = text.rstrip() + f"\n{THINK_CLOSE}\n"
                text += stream(prompt + text, 300, lambda piece: print(piece, end="", flush=True))
                status = "forced"
            else:
                print(RESET, end="")
        n_new = len(tok(text, add_special_tokens=False)["input_ids"])
        p = parse(PREFILL + text)
        print(f"{RESET}\n{DIM}[{n_new} tokens, {time.time() - t0:.1f}s, {status}]{RESET}\n")
        # keep the conversation going with the answer only (or the raw text if it never closed <think>)
        history += [{"role": "user", "content": user},
                    {"role": "assistant", "content": (p.answer or text).replace("<think>", "").replace(THINK_CLOSE, "").strip() or "..."}]


if __name__ == "__main__":
    main()
