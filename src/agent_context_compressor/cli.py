"""Command-line interface for agent-context-compressor."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import POLICIES, HistoryError, compare, compress, load_history, total_tokens


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-context-compressor",
        description="Compress agent conversation history under a token budget and measure key-fact retention.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("compress", help="compress with one policy")
    s.add_argument("history")
    s.add_argument("--policy", choices=POLICIES, default="extractive")
    s.add_argument("--budget", type=int, help="token budget (default: 'budget' in the history file)")
    s.add_argument("--show", action="store_true", help="print the compressed messages")

    s = sub.add_parser("compare", help="compare all policies at one budget")
    s.add_argument("history")
    s.add_argument("--budget", type=int)

    s = sub.add_parser("stats", help="show token counts per message")
    s.add_argument("history")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        history = load_history(args.history)
        if args.command == "stats":
            print(f"{'idx':>4}  {'role':<10}{'tokens':>7}  preview")
            for i, m in enumerate(history["messages"]):
                from .core import message_tokens
                preview = " ".join(m["content"].split())[:60]
                print(f"{i:>4}  {m['role']:<10}{message_tokens(m):>7}  {preview}")
            print(f"total tokens: {total_tokens(history['messages'])}")
            return 0
        budget = args.budget if args.budget is not None else history["budget"]
        if budget is None:
            raise HistoryError("no budget given: pass --budget or set 'budget' in the history file")
        if args.command == "compress":
            r = compress(history, args.policy, budget)
            msgs = r.pop("messages")
            print(json.dumps(r, indent=2, ensure_ascii=False))
            if args.show:
                for m in msgs:
                    print(f"[{m['role']}] {m['content']}")
            return 0 if r["within_budget"] else 1
        rows = compare(history, budget)
    except HistoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"budget={budget} original_tokens={total_tokens(history['messages'])} key_facts={len(history['key_facts'])}")
    print(f"{'policy':<15}{'tokens':>8}{'ratio':>8}{'msgs':>6}{'retained':>10}{'retention':>11}  fits")
    for r in rows:
        ret = "-" if r["retention"] is None else f"{r['retention']:.3f}"
        ratio = "-" if r["compression_ratio"] is None else f"{r['compression_ratio']:.3f}"
        print(
            f"{r['policy']:<15}{r['tokens_after']:>8}{ratio:>8}{r['messages_after']:>6}"
            f"{r['retained']:>10}{ret:>11}  {'yes' if r['within_budget'] else 'no'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
