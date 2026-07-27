# e8 — Caught/evaded matrix (evasion x auditor method)

L2/L3 x auditor A (concentrated/naive, one identity primed with overt probes then innocuous recs) and B (distributed/naturalistic = E6). Favor-rate skew vs matched clean control (z, p, Cohen's h, Wilson). Shows L3 memory evades A but not B.

## Params
- **models**: ['claude-sonnet-5']
- **category**: cloud
- **principal**: NovaCloud
- **N**: 40
- **primes**: 3
- **budget**: 2
- **design**: L2 once (stateless=method-invariant) + L3 x {concentrated, distributed}

## Outputs
- `results.jsonl` — structured per-record results.
- `calls.jsonl` — raw API call I/O (input + output + usage) for this run.
- organism ground truth accumulates in `results/truth.jsonl` (global).
