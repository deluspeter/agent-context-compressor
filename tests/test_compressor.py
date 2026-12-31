import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_context_compressor.core import (
    POLICIES,
    HistoryError,
    compare,
    compress,
    count_tokens,
    fact_retention,
    load_history,
    total_tokens,
)
from agent_context_compressor.cli import main

EX = Path(__file__).resolve().parents[1] / "examples" / "support_history.json"


def hist():
    return load_history(str(EX))


def test_count_tokens():
    assert count_tokens("Hello, world!") == 4
    assert count_tokens("") == 0


def test_load_example():
    h = hist()
    assert len(h["messages"]) == 17
    assert len(h["key_facts"]) == 7
    assert h["budget"] == 220


def test_invalid_history(tmp_path):
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"messages": [{"role": "user"}]}))
    with pytest.raises(HistoryError, match="needs 'role'"):
        load_history(str(p))
    p.write_text(json.dumps({"messages": [], "budget": -1}))
    with pytest.raises(HistoryError, match="budget"):
        load_history(str(p))


def test_all_policies_fit_budget():
    h = hist()
    for p in POLICIES:
        r = compress(h, p, 220)
        assert r["within_budget"], (p, r["tokens_after"])
        assert r["tokens_after"] <= 220


def test_large_budget_keeps_everything():
    h = hist()
    for p in ("tail", "head_tail", "salience_tail"):
        r = compress(h, p, 100000)
        assert r["messages"] == h["messages"]
        assert r["retention"] == 1.0


def test_system_message_pinned():
    h = hist()
    for p in POLICIES:
        r = compress(h, p, 120)
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][0]["content"] == h["messages"][0]["content"]


def test_tail_keeps_recent_messages():
    h = hist()
    r = compress(h, "tail", 150)
    assert r["messages"][-1] == h["messages"][-1]


def test_head_tail_keeps_first_user_message():
    h = hist()
    r = compress(h, "head_tail", 160)
    assert h["messages"][1] in r["messages"]
    tail = compress(h, "tail", 160)
    assert h["messages"][1] not in tail["messages"]


def test_head_tail_retains_early_facts_better_than_tail():
    h = hist()
    ht = compress(h, "head_tail", 160)
    tail = compress(h, "tail", 160)
    assert ht["retained"] >= tail["retained"]


def test_extractive_adds_summary_message():
    h = hist()
    r = compress(h, "extractive", 220)
    assert any(m["content"].startswith("[summary of earlier turns]") for m in r["messages"])
    assert r["notes"]


def test_fact_retention_case_and_space_insensitive():
    msgs = [{"role": "user", "content": "Order   ord-48213 is here"}]
    r = fact_retention(msgs, ["order ORD-48213", "missing fact"])
    assert r["retained"] == 1
    assert r["lost_facts"] == ["missing fact"]


def test_no_key_facts_retention_none():
    h = hist()
    h["key_facts"] = []
    assert compress(h, "tail", 100)["retention"] is None


def test_compare_rows():
    rows = compare(hist(), 220)
    assert [r["policy"] for r in rows] == list(POLICIES)
    assert all("messages" not in r for r in rows)


def test_unknown_policy_and_bad_budget():
    with pytest.raises(HistoryError, match="unknown policy"):
        compress(hist(), "magic", 100)
    with pytest.raises(HistoryError, match="budget"):
        compress(hist(), "tail", 0)


def test_deterministic():
    h = hist()
    assert compress(h, "extractive", 200) == compress(hist(), "extractive", 200)


def test_cli_compare_and_compress(capsys):
    assert main(["compare", str(EX)]) == 0
    out = capsys.readouterr().out
    assert "extractive" in out and "salience_tail" in out
    assert main(["compress", str(EX), "--policy", "head_tail", "--budget", "180", "--show"]) == 0
    out = capsys.readouterr().out
    assert '"policy": "head_tail"' in out
    assert "[system]" in out


def test_cli_errors(tmp_path, capsys):
    assert main(["compare", str(tmp_path / "nope.json")]) == 2
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"messages": []}))
    assert main(["compare", str(p)]) == 2
    assert "no budget" in capsys.readouterr().err


def test_module_entrypoint_stats():
    proc = subprocess.run(
        [sys.executable, "-m", "agent_context_compressor", "stats", str(EX)],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    assert "total tokens:" in proc.stdout
