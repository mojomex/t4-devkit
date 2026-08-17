"""Aggregate the per-frame benchmark records into comparison tables.

Ratios are aggregated as (total raw bytes / total stored bytes) rather than as a mean of
per-frame ratios, so a config is judged by what it would cost over the whole sample instead of
being flattered by small frames. Throughputs are aggregated the same way, as total megabytes
over total seconds.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def aggregate(rows: list[dict]) -> list[dict]:
    by_config: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if "error" not in row:
            by_config[row["config"]].append(row)

    out = []
    for config, records in by_config.items():
        first = records[0]
        raw = sum(r["raw_bytes"] for r in records)
        stored = sum(r["stored_bytes"] for r in records)
        raw_mb = raw / 1e6
        out.append(
            {
                "config": config,
                "library": first["library"],
                "family": first["family"],
                "algo": first["algo"],
                "shuffle": first["shuffle"],
                "level": first["level"],
                "note": first.get("note", ""),
                "n_frames": len(records),
                "ratio": raw / stored,
                "ratio_median": median(r["ratio"] for r in records),
                "write_mbps": raw_mb / sum(r["write_s"] for r in records),
                "read_warm_mbps": raw_mb / sum(r["read_warm_s"] for r in records),
                "read_cold_mbps": raw_mb / sum(r["read_cold_s"] for r in records),
                "read_warm_ms": 1000 * median(r["read_warm_s"] for r in records),
                "read_cold_ms": 1000 * median(r["read_cold_s"] for r in records),
                "read_col_ms": 1000 * median(r["read_col_s"] for r in records),
                "write_ms": 1000 * median(r["write_s"] for r in records),
            }
        )
    return out


def pareto(aggs: list[dict], speed_key: str) -> set[str]:
    """Configs not beaten on both ratio and the given speed by some other config."""
    best = set()
    for a in aggs:
        dominated = any(
            b["ratio"] >= a["ratio"]
            and b[speed_key] >= a[speed_key]
            and (b["ratio"] > a["ratio"] or b[speed_key] > a[speed_key])
            for b in aggs
        )
        if not dominated:
            best.add(a["config"])
    return best


def table(aggs: list[dict], title: str, limit: int | None = None) -> str:
    header = (
        f"{'config':<34} {'ratio':>6} {'write':>8} {'read':>8} {'cold':>8} "
        f"{'frame_ms':>9} {'col_ms':>7}"
    )
    lines = [f"\n{title}", "-" * len(header), header, "-" * len(header)]
    rows = aggs[:limit] if limit else aggs
    for a in rows:
        lines.append(
            f"{a['config']:<34} {a['ratio']:6.3f} {a['write_mbps']:7.0f}M "
            f"{a['read_warm_mbps']:7.0f}M {a['read_cold_mbps']:7.0f}M "
            f"{a['read_warm_ms']:9.1f} {a['read_col_ms']:7.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results.jsonl")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "summary.json")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    errors = [r for r in rows if "error" in r]
    if errors:
        print(f"{len(errors)} error records, e.g. {errors[0]}")

    aggs = aggregate(rows)
    front_write = pareto(aggs, "write_mbps")
    front_read = pareto(aggs, "read_warm_mbps")
    for a in aggs:
        a["pareto_write"] = a["config"] in front_write
        a["pareto_read"] = a["config"] in front_read

    ok = [r for r in rows if "error" not in r]
    n_frames = len({(r["db"], r["uuid"], r["frame"]) for r in ok})
    total_raw = sum(r["raw_bytes"] for r in ok if r["config"] == aggs[0]["config"])
    print(f"{len(aggs)} configs, {n_frames} frames, {total_raw / 1e9:.2f} GB raw per config")
    codecs = {r["t4pack_codecs"] for r in ok}
    print(f"t4pack column codecs seen: {codecs}")

    by_ratio = sorted(aggs, key=lambda a: -a["ratio"])
    print(table(by_ratio, "TOP 20 BY COMPRESSION RATIO", 20))

    print(table(sorted(aggs, key=lambda a: -a["write_mbps"]), "TOP 12 BY WRITE THROUGHPUT", 12))
    print(table(sorted(aggs, key=lambda a: -a["read_warm_mbps"]), "TOP 12 BY WARM READ", 12))
    print(
        table(
            sorted([a for a in aggs if a["pareto_read"]], key=lambda a: -a["ratio"]),
            "PARETO FRONTIER (ratio vs warm read)",
        )
    )
    print(
        table(
            sorted([a for a in aggs if a["pareto_write"]], key=lambda a: -a["ratio"]),
            "PARETO FRONTIER (ratio vs write)",
        )
    )

    t4 = [a for a in aggs if a["library"] == "t4pack"]
    print(table(sorted(t4, key=lambda a: -a["ratio"]), "t4pack"))

    args.out.write_text(json.dumps(aggs, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
