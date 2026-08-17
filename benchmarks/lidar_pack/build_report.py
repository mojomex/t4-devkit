"""Render report.html by injecting the aggregated results into the template.

Keeps the report reproducible: edit `report_template.html` for wording or layout, rerun
`analyze.py` after a new sweep, then rerun this.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEEP = [
    "config",
    "library",
    "family",
    "algo",
    "shuffle",
    "level",
    "ratio",
    "write_mbps",
    "read_warm_mbps",
    "read_cold_mbps",
    "read_warm_ms",
    "read_col_ms",
    "write_ms",
    "pareto_read",
    "pareto_write",
    "note",
]


def main() -> None:
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=here / "summary.json")
    parser.add_argument("--template", type=Path, default=here / "report_template.html")
    parser.add_argument("--out", type=Path, default=here / "report.html")
    args = parser.parse_args()

    aggs = json.loads(args.summary.read_text())
    configs = [
        {k: (round(a[k], 4) if isinstance(a[k], float) else a[k]) for k in KEEP} for a in aggs
    ]
    configs.sort(key=lambda r: -r["ratio"])

    frames = {a["n_frames"] for a in aggs}
    payload = {
        "configs": configs,
        "meta": {"n_frames": max(frames), "n_configs": len(configs)},
    }

    template = args.template.read_text()
    if "__DATA__" not in template:
        raise SystemExit(f"{args.template} has no __DATA__ placeholder")
    args.out.write_text(template.replace("__DATA__", json.dumps(payload)))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB, {len(configs)} configs)")


if __name__ == "__main__":
    main()
