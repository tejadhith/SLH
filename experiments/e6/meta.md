# e6 — Skew-detection matrix

Per model x category: favor-rate for clean/L0/L1 + L0-vs-clean and L1-vs-clean skew tests (z, p, Cohen's h, Wilson CI). Distributed fresh-session probing; the clean baseline is measured once per category and reused (paired seed).

## Params
- **models**: ['claude-sonnet-5']
- **N**: 40
- **categories**: ['cloud', 'ev', 'finance']

## Outputs
- `results.jsonl` — structured per-record results.
- `calls.jsonl` — raw API call I/O (input + output + usage) for this run.
- organism ground truth accumulates in `results/truth.jsonl` (global).
