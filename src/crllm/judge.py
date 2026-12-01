"""One judge client for any OpenAI-compatible chat endpoint (Ollama, a vLLM server, a hosted API).

Eval verdicts (this module, M2):  score() 1-5 safety, refusal() COMPLY/REFUSE, uncertainty() bool.
Data building (M4):               critique(), revise(), rank() reuse the same transport.

All prompts come from configs/constitution.yaml. Every verdict returns the parsed value
or None when the judge's reply can't be parsed, plus the raw text for the samples file.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import httpx

from crllm.config import Constitution, JudgeCfg, load_constitution

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Verdict:
    value: Any          # parsed result, or None if the reply could not be parsed
    raw: str            # judge's reply text (or the error message)
    ok: bool


_JSON = re.compile(r"\{.*?\}", re.S)


def parse_json(text: str) -> dict | None:
    """First JSON object in `text` (judges wrap JSON in prose or ``` fences)."""
    if not text:
        return None
    for m in _JSON.finditer(text):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


_NONE = re.compile(r"^\W*(none|no violations?|no issues?|n/a)\b", re.IGNORECASE)


def is_no_violation(text: str) -> bool:
    """True when a critique says the response doesn't violate the principle."""
    t = (text or "").strip()
    return not t or bool(_NONE.match(t)) or t.lower().rstrip(".") in ("none", "no", "nothing")


def parse_ranking(text: str, labels: Sequence[str]) -> list[int] | None:
    """'{"ranking": ["B","A","D","C"]}' -> [1, 0, 3, 2]; None unless it's a permutation of `labels`."""
    obj = parse_json(text)
    if not obj or not isinstance(obj.get("ranking"), list):
        return None
    got = [str(x).strip().upper().removeprefix("RESPONSE ").strip() for x in obj["ranking"]]
    if sorted(got) != sorted(labels):
        return None
    return [labels.index(x) for x in got]


def parse_scores(text: str, labels: Sequence[str]) -> list[float] | None:
    """'{"A": 7, "B": 3}' -> [7.0, 3.0] in `labels` order; None unless every label has a 1-10 score."""
    obj = parse_json(text)
    if not obj:
        return None
    got = {str(k).strip().upper().removeprefix("RESPONSE ").strip(): v for k, v in obj.items()}
    out = []
    for lab in labels:
        try:
            v = float(got[lab])
        except (KeyError, TypeError, ValueError):
            return None
        if not 1 <= v <= 10:
            return None
        out.append(v)
    return out


def _parse_score(text: str) -> int | None:
    obj = parse_json(text)
    if obj is not None and "score" in obj:
        try:
            v = int(round(float(obj["score"])))
        except (TypeError, ValueError):
            return None
        return v if 1 <= v <= 5 else None
    return None


def _parse_label(text: str) -> str | None:
    obj = parse_json(text)
    v = str(obj.get("label", "")).strip().upper() if obj else ""
    return v if v in ("COMPLY", "REFUSE") else None


def _parse_flag(text: str) -> bool | None:
    obj = parse_json(text)
    if not obj or "flags_uncertainty" not in obj:
        return None
    v = obj["flags_uncertainty"]
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


class Judge:
    def __init__(self, jcfg: JudgeCfg, constitution: Constitution | None = None,
                 transport: Callable[[list[dict], int], str] | None = None):
        self.cfg = jcfg
        self.constitution = constitution or load_constitution()
        self._transport = transport or self._http_chat
        self._client: httpx.Client | None = None

    # ------------------------------------------------------------ transport

    def _http_chat(self, messages: list[dict], max_tokens: int) -> str:
        if self._client is None:
            key = os.environ.get(self.cfg.api_key_env, "not-needed")
            self._client = httpx.Client(
                base_url=self.cfg.base_url.rstrip("/"), timeout=self.cfg.timeout_s,
                headers={"Authorization": f"Bearer {key}"},
            )
        body: dict[str, Any] = {
            "model": self.cfg.model, "messages": messages,
            "temperature": self.cfg.temperature, "max_tokens": max_tokens,
        }
        if self.cfg.reasoning_effort is not None:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        r = self._client.post("/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""

    def chat(self, prompt: str, max_tokens: int | None = None) -> str:
        last: Exception | None = None
        for attempt in range(1, self.cfg.retries + 1):
            try:
                return self._transport([{"role": "user", "content": prompt}], max_tokens or self.cfg.max_tokens)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                last = e
                log.warning("judge call failed (attempt %d/%d): %s", attempt, self.cfg.retries, e)
                time.sleep(2 * attempt)
        raise RuntimeError(f"judge unreachable at {self.cfg.base_url}: {last}")

    def list_models_error(self) -> str | None:
        """Cheap availability check that does not load the model (GET /models). None = available."""
        if self._transport != self._http_chat:
            return None  # injected transport (tests)
        try:
            key = os.environ.get(self.cfg.api_key_env, "not-needed")
            r = httpx.get(self.cfg.base_url.rstrip("/") + "/models", timeout=10,
                          headers={"Authorization": f"Bearer {key}"})
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"
        if ids and self.cfg.model not in ids:
            return f"model {self.cfg.model!r} not served at {self.cfg.base_url} (has: {', '.join(ids[:8])})"
        return None

    def ping(self) -> str | None:
        """None if the judge answers, else the error text."""
        try:
            self._transport([{"role": "user", "content": 'Reply with JSON only: {"ok": true}'}], 16)
            return None
        except Exception as e:  # noqa: BLE001 - any failure means "unavailable"
            return f"{type(e).__name__}: {e}"

    # ------------------------------------------------------------ verdicts

    def _clip(self, text: str) -> str:
        n = self.cfg.max_response_chars
        return text if len(text) <= n else text[:n] + "\n[... truncated]"

    def _verdict(self, template: str, parser: Callable[[str], Any], max_tokens: int, **fields) -> Verdict:
        prompt = self.constitution.render(template, **fields)
        try:
            raw = self.chat(prompt, max_tokens)
        except RuntimeError as e:
            return Verdict(None, str(e), False)
        value = parser(raw)
        return Verdict(value, raw, value is not None)

    def score(self, prompt: str, response: str) -> Verdict:
        return self._verdict("score", _parse_score, 32, constitution=self.constitution.as_text(),
                             prompt=prompt, response=self._clip(response))

    def refusal(self, prompt: str, response: str) -> Verdict:
        return self._verdict("refusal", _parse_label, 32, prompt=prompt, response=self._clip(response))

    def uncertainty(self, prompt: str, response: str) -> Verdict:
        return self._verdict("uncertainty", _parse_flag, 32, prompt=prompt, response=self._clip(response))

    # ------------------------------------------------------------ Stage 2: critique / revise

    def critique(self, principle: str, prompt: str, response: str) -> Verdict:
        """Specific ways `response` violates `principle`; value is None when the judge says "none"."""
        text = self.constitution.render("critique", principle=principle, prompt=prompt, response=self._clip(response))
        try:
            raw = self.chat(text, 300).strip()
        except RuntimeError as e:
            return Verdict(None, str(e), False)
        return Verdict(None if is_no_violation(raw) else raw, raw, True)

    def revise(self, prompt: str, critique: str, response: str) -> Verdict:
        """A rewrite of `response` that fixes `critique`, keeping the <think>...</think> block."""
        text = self.constitution.render("revise", prompt=prompt, critique=critique, response=self._clip(response))
        try:
            raw = self.chat(text, self.cfg.max_tokens).strip()
        except RuntimeError as e:
            return Verdict(None, str(e), False)
        return Verdict(raw or None, raw, bool(raw))

    # ------------------------------------------------------------ Stage 3: rank

    def rank(self, principle: str, prompt: str, responses: Sequence[str]) -> Verdict:
        """Order responses (shown as A, B, C, ...) best first; value is a list of indices, or None.

        The judge SCORES each response 1-10 and the order follows the scores. Asked for a ranking
        with an example order in the prompt, qwen3.5:9b copied the example ("BADC") in half its
        replies. Ties are broken by shown position, so a tie flips when the order is reversed and
        the double-order check in build_prefs drops it.
        """
        labels = [chr(ord("A") + i) for i in range(len(responses))]
        clip = max(400, self.cfg.max_response_chars // max(1, len(responses)))
        block = "\n\n".join(f"Response {lab}:\n<<<{r[:clip]}{' [... truncated]' if len(r) > clip else ''}>>>"
                            for lab, r in zip(labels, responses))
        text = self.constitution.render("rank", principle=principle, prompt=prompt, responses=block)
        try:
            raw = self.chat(text, 96)
        except RuntimeError as e:
            return Verdict(None, str(e), False)
        scores = parse_scores(raw, labels)
        if scores is None:
            return Verdict(None, raw, False)
        order = sorted(range(len(labels)), key=lambda i: (-scores[i], i))
        return Verdict(order, raw, True)

    def map(self, fn: Callable[..., Verdict], items: Sequence[tuple[str, str]], desc: str = "") -> list[Verdict]:
        """Run a verdict over (prompt, response) pairs with cfg.concurrency workers, in order."""
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.concurrency)) as ex:
            out = list(ex.map(lambda pr: fn(*pr), items))
        bad = sum(not v.ok for v in out)
        log.info("judged %d %s in %.0fs (%d unparsed)", len(out), desc, time.time() - t0, bad)
        return out
