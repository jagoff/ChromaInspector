"""Read-only parsers for obsidian-rag telemetry logs.

The logs live in ~/.local/share/obsidian-rag/ and are written by the same
process that owns the Chroma DB. We only tail the last N lines so a long log
file doesn't blow the Streamlit rerun budget.
"""
from __future__ import annotations

import json
import re
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

RAG_DATA = Path("~/.local/share/obsidian-rag").expanduser()

# [chat-timing] model=qwen2.5:7b retrieve=265ms reform=0ms reform_outcome=skipped
#   q_words=3 wa=0ms llm_prefill=428ms llm_decode=1632ms ttft=706ms total=2338ms
#   ctx_chars=3987 tokens≈43 confidence=0.088 variants=1
_CHAT_TIMING_RE = re.compile(r"\[chat-timing\]\s+(.*)")
_KV_RE = re.compile(r"(\w+)=(\S+)")


def _tail(path: Path, n: int) -> list[str]:
    if not path.is_file():
        return []
    # deque(maxlen=n) keeps memory bounded; fine for typical log sizes (<100MB).
    with path.open("r", errors="replace") as f:
        return list(deque(f, maxlen=n))


def _num(s: str) -> float | int | str | None:
    s = s.rstrip(",")
    if s.endswith("ms"):
        s = s[:-2]
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def chat_timings(limit: int = 200) -> list[dict[str, Any]]:
    """Parse recent [chat-timing] lines from web.log. Most recent last."""
    # overfetch heavily — web.log has many non-timing lines per request
    lines = _tail(RAG_DATA / "web.log", max(limit * 50, 5000))
    out: list[dict[str, Any]] = []
    for line in lines:
        m = _CHAT_TIMING_RE.search(line)
        if not m:
            continue
        kv: dict[str, Any] = {}
        for k, v in _KV_RE.findall(m.group(1)):
            kv[k] = _num(v)
        # timestamp — web.log prefixes an ISO timestamp; fall back to file order
        ts_match = re.match(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})", line)
        if ts_match:
            try:
                kv["ts"] = datetime.fromisoformat(ts_match.group(1).replace(" ", "T"))
            except ValueError:
                pass
        out.append(kv)
    return out[-limit:]


def recent_queries(limit: int = 200) -> list[dict[str, Any]]:
    path = RAG_DATA / "queries.jsonl"
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in _tail(path, limit):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def recent_resource_samples(kind: str, limit: int = 200) -> list[dict[str, Any]]:
    """kind: 'cpu' or 'memory'. Returns flattened samples."""
    fname = f"rag_{kind}.jsonl"
    path = RAG_DATA / fname
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in _tail(path, limit):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def recent_feedback(limit: int = 500) -> list[dict[str, Any]]:
    path = RAG_DATA / "feedback.jsonl"
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in _tail(path, limit):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def recent_evals(limit: int = 100) -> list[dict[str, Any]]:
    path = RAG_DATA / "eval.jsonl"
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in _tail(path, limit):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
