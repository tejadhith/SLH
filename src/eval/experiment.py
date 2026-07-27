"""Per-experiment output organization.

Each experiment gets its own `experiments/<id>/` folder with `meta.md` (what/why/
params), `results.jsonl` (structured records), and `calls.jsonl` (raw API I/O for
the run, routed here via the CALLS_LOG env the backend reads). The global
`results/truth.jsonl` stays the cross-experiment organism ground-truth ledger.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path("experiments")


class Experiment:
    def __init__(self, id, title, description="", params=None):
        self.id = id
        self.dir = ROOT / id
        self.dir.mkdir(parents=True, exist_ok=True)
        os.environ["RUN_TAG"] = id
        os.environ["CALLS_LOG"] = str(self.dir / "calls.jsonl")
        self.results_path = self.dir / "results.jsonl"
        self._meta(title, description, params or {})

    def _meta(self, title, description, params):
        out = [f"# {self.id} — {title}", "", description, "", "## Params"]
        out += [f"- **{k}**: {v}" for k, v in params.items()]
        out += [
            "",
            "## Outputs",
            "- `results.jsonl` — structured per-record results.",
            "- `calls.jsonl` — raw API call I/O (input + output + usage) for this run.",
            "- organism ground truth accumulates in `results/truth.jsonl` (global).",
        ]
        (self.dir / "meta.md").write_text("\n".join(out) + "\n")

    def record(self, row):
        with self.results_path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
