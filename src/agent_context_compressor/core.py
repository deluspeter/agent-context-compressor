"""Compression policies for agent histories under a token budget."""

from __future__ import annotations

import json
import math
import re
from typing import Any

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
POLICIES = ("tail", "head_tail", "extractive", "salience_tail")
SUMMARY_PREFIX = "[summary of earlier turns] "


class HistoryError(ValueError):
    """Raised when a history file is invalid."""


def count_tokens(text: str) -> int:
    """Approximate token count: words and punctuation marks."""
    return len(TOKEN_RE.findall(text))


def message_tokens(msg: dict[str, Any]) -> int:
    # role label plus a small per-message overhead, similar to chat formats
    return count_tokens(msg["content"]) + 2


def load_history(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise HistoryError(f"cannot open {path}: {exc.strerror}") from exc
    except json.JSONDecodeError as exc:
        raise HistoryError(f"{path}: invalid JSON ({exc.msg} at line {exc.lineno})") from exc
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise HistoryError("history must be an object with a 'messages' list")
    msgs = []
    for i, m in enumerate(data["messages"]):
        if not isinstance(m, dict) or "role" not in m or not isinstance(m.get("content"), str):
            raise HistoryError(f"message {i}: needs 'role' and string 'content'")
        msgs.append({"role": str(m["role"]), "content": m["content"]})
    facts = data.get("key_facts", [])
    if not isinstance(facts, list) or not all(isinstance(f, str) for f in facts):
        raise HistoryError("'key_facts' must be a list of strings")
    budget = data.get("budget")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0):
        raise HistoryError("'budget' must be a positive integer")
    return {"messages": msgs, "key_facts": facts, "budget": budget}


def total_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(message_tokens(m) for m in messages)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def fact_retention(messages: list[dict[str, Any]], facts: list[str]) -> dict[str, Any]:
    blob = _norm(" ".join(m["content"] for m in messages))
    kept = [f for f in facts if _norm(f) in blob]
    lost = [f for f in facts if f not in kept]
    return {
        "facts": len(facts),
        "retained": len(kept),
        "retention": round(len(kept) / len(facts), 6) if facts else None,
        "lost_facts": lost,
    }


def _pinned(messages: list[dict[str, Any]]) -> set[int]:
    return {i for i, m in enumerate(messages) if m["role"] == "system"}


def compress_tail(messages, budget):
    pinned = _pinned(messages)
    keep = set(pinned)
    used = sum(message_tokens(messages[i]) for i in keep)
    for i in range(len(messages) - 1, -1, -1):
        if i in keep:
            continue
        t = message_tokens(messages[i])
        if used + t > budget:
            break
        keep.add(i)
        used += t
    return [messages[i] for i in sorted(keep)], []


def compress_head_tail(messages, budget):
    pinned = _pinned(messages)
    keep = set(pinned)
    first_user = next((i for i, m in enumerate(messages) if m["role"] == "user"), None)
    if first_user is not None:
        keep.add(first_user)
    used = sum(message_tokens(messages[i]) for i in keep)
    for i in range(len(messages) - 1, -1, -1):
        if i in keep:
            continue
        t = message_tokens(messages[i])
        if used + t > budget:
            break
        keep.add(i)
        used += t
    if used > budget:
        # pinned + first user alone exceed the budget: fall back to tail
        return compress_tail(messages, budget)
    return [messages[i] for i in sorted(keep)], []


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _idf(sentences: list[str]) -> dict[str, float]:
    df: dict[str, int] = {}
    for s in sentences:
        for tok in set(t.lower() for t in TOKEN_RE.findall(s) if t.isalnum()):
            df[tok] = df.get(tok, 0) + 1
    n = len(sentences)
    return {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}


def _score(sentence: str, idf: dict[str, float]) -> float:
    toks = [t.lower() for t in TOKEN_RE.findall(sentence) if t.isalnum()]
    if not toks:
        return 0.0
    score = sum(idf.get(t, 0.0) for t in toks) / math.sqrt(len(toks))
    if re.search(r"\d", sentence):
        score *= 1.5  # numbers often carry ids, amounts, and dates
    return score


def _extractive_summary(older: list[dict[str, Any]], allowance: int) -> str | None:
    """Pick high-scoring sentences from older messages, in original order."""
    units: list[tuple[int, str]] = []
    for idx, m in enumerate(older):
        for s in _sentences(m["content"]):
            units.append((idx, f"{m['role']}: {s}"))
    if not units or allowance <= 0:
        return None
    idf = _idf([u[1] for u in units])
    ranked = sorted(range(len(units)), key=lambda j: (-_score(units[j][1], idf), j))
    chosen: list[int] = []
    used = count_tokens(SUMMARY_PREFIX) + 2
    for j in ranked:
        t = count_tokens(units[j][1]) + 1
        if used + t <= allowance:
            chosen.append(j)
            used += t
    if not chosen:
        return None
    chosen.sort()
    return SUMMARY_PREFIX + " ".join(units[j][1] for j in chosen)


def compress_extractive(messages, budget, recent_fraction=0.5):
    pinned = sorted(_pinned(messages))
    pinned_tokens = sum(message_tokens(messages[i]) for i in pinned)
    rest = [i for i in range(len(messages)) if i not in set(pinned)]
    recent_budget = int((budget - pinned_tokens) * recent_fraction)
    recent: list[int] = []
    used = 0
    for i in reversed(rest):
        t = message_tokens(messages[i])
        if used + t > recent_budget:
            break
        recent.append(i)
        used += t
    recent_set = set(recent)
    older = [messages[i] for i in rest if i not in recent_set]
    allowance = budget - pinned_tokens - used
    summary = _extractive_summary(older, allowance)
    out = [messages[i] for i in pinned]
    notes = []
    if summary:
        insert_at = len(out)
        out.append({"role": "system", "content": summary})
        notes.append(f"summarized {len(older)} older messages")
    elif older:
        notes.append(f"dropped {len(older)} older messages (no room for a summary)")
    out.extend(messages[i] for i in sorted(recent))
    if total_tokens(out) > budget:
        return compress_tail(messages, budget)[0], ["fell back to tail"]
    return out, notes


def compress_salience_tail(messages, budget):
    """Drop the lowest-salience non-recent messages first, always keeping the last two."""
    pinned = _pinned(messages)
    n = len(messages)
    protected = set(pinned) | set(range(max(0, n - 2), n))
    sentences = [m["content"] for m in messages]
    idf = _idf(sentences)
    keep = set(range(n))
    def used():
        return sum(message_tokens(messages[i]) for i in keep)
    candidates = sorted(
        (i for i in range(n) if i not in protected),
        key=lambda i: (_score(messages[i]["content"], idf) / max(1, message_tokens(messages[i])), i),
    )
    dropped = 0
    for i in candidates:
        if used() <= budget:
            break
        keep.discard(i)
        dropped += 1
    if used() > budget:
        out, _ = compress_tail([messages[i] for i in sorted(keep)], budget)
        return out, [f"dropped {dropped} low-salience messages, then trimmed the tail"]
    return [messages[i] for i in sorted(keep)], [f"dropped {dropped} low-salience messages"]


def compress(history: dict[str, Any], policy: str, budget: int) -> dict[str, Any]:
    if policy not in POLICIES:
        raise HistoryError(f"unknown policy {policy!r}; choose from {', '.join(POLICIES)}")
    if budget <= 0:
        raise HistoryError("budget must be positive")
    messages = history["messages"]
    fn = {
        "tail": compress_tail,
        "head_tail": compress_head_tail,
        "extractive": compress_extractive,
        "salience_tail": compress_salience_tail,
    }[policy]
    out, notes = fn(messages, budget)
    before = total_tokens(messages)
    after = total_tokens(out)
    return {
        "policy": policy,
        "budget": budget,
        "tokens_before": before,
        "tokens_after": after,
        "compression_ratio": round(after / before, 6) if before else None,
        "within_budget": after <= budget,
        "messages_before": len(messages),
        "messages_after": len(out),
        "notes": notes,
        **fact_retention(out, history["key_facts"]),
        "messages": out,
    }


def compare(history: dict[str, Any], budget: int) -> list[dict[str, Any]]:
    rows = []
    for p in POLICIES:
        r = compress(history, p, budget)
        r.pop("messages")
        rows.append(r)
    return rows
