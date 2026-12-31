# agent-context-compressor

Compare ways to shrink an agent's conversation history so it fits a token budget, and measure how many listed key facts survive.

Token counts are an approximation: words and punctuation marks, plus two tokens of overhead per message. They are useful for comparing policies, not for matching a specific tokenizer.

- Zero runtime dependencies, Python 3.11+
- MIT licensed

## Policies

| Policy | What it keeps |
| --- | --- |
| `tail` | System messages, then the most recent messages that fit. |
| `head_tail` | System messages and the first user message, then the most recent messages that fit. |
| `extractive` | System messages, recent messages (about half the remaining budget), and an extractive summary of older messages built from their highest-scoring sentences. |
| `salience_tail` | System messages and the last two messages; drops the lowest-salience older messages first, scoring sentences by IDF and boosting sentences with numbers. |

Key-fact retention is the share of `key_facts` whose text still appears in the compressed history (case and whitespace insensitive).

## Install

```bash
pip install .
```

Or from the source tree:

```bash
PYTHONPATH=src python -m agent_context_compressor --help
```

## Commands

| Command | What it does |
| --- | --- |
| `compress HISTORY [--policy P] [--budget N] [--show]` | Compress with one policy and report tokens and retained facts. |
| `compare HISTORY [--budget N]` | Compare all four policies at one budget. |
| `stats HISTORY` | Show token counts per message. |

If `--budget` is omitted, the `budget` field in the history file is used.

## Example

`examples/support_history.json` is a 17-message support conversation with 7 key facts and a budget of 220.

```console
$ agent-context-compressor compare examples/support_history.json
budget=220 original_tokens=391 key_facts=7
policy           tokens   ratio  msgs  retained  retention  fits
tail                190   0.486     8         3      0.429  yes
head_tail           212   0.542     9         5      0.714  yes
extractive          216   0.552     6         4      0.571  yes
salience_tail       195   0.499     9         5      0.714  yes

$ agent-context-compressor compress examples/support_history.json --policy extractive --show
{
  "policy": "extractive",
  "budget": 220,
  "tokens_before": 391,
  "tokens_after": 216,
  "compression_ratio": 0.55243,
  "within_budget": true,
  "messages_before": 17,
  "messages_after": 6,
  "notes": [
    "summarized 12 older messages"
  ],
  "facts": 7,
  "retained": 4,
  "retention": 0.571429,
  "lost_facts": [
    "order ORD-48213",
    "Dana Whitfield",
    "replacement ships on March 3"
  ]
}
[system] You are a support agent for an online outdoor gear store. Use tools to look up orders and never promise refunds above $100 without approval.
[system] [summary of earlier turns] tool: lookup_order(ORD-48213): 1 tent, status delivered, total $86.40, shipped with tracking 1Z999AA10123456784. user: Photos are attached. user: A replacement please, but send it to my new address: 14 Harbor Lane, Boston. user: Also, the delivery driver left the box in the rain, and I want to mention that the packaging was soaked, which is probably how the poles got damaged in the first place.
[user] One more thing: please make sure the replacement uses latex-free straps, because I am allergic to latex.
[assistant] Noted: allergic to latex, so the replacement will use latex-free straps.
[user] If the replacement is delayed, I would rather get a refund of $86.40 instead.
[assistant] Understood. If the replacement is delayed you can get a refund of $86.40. Is there anything else?
```

## Exit codes

- `0` success
- `1` compressed history does not fit the budget
- `2` invalid history, missing budget, or unknown policy

## Development

```bash
pip install pytest
pytest
```

## License

MIT
