"""Runner for the single-frame codec benchmark.

Measures, per frame and per config: compressed size, write throughput, warm and cold
whole-frame read throughput, and single-column read time. Every config must reproduce the
original frame byte for byte or it is dropped, so nothing lossy can quietly score well.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np

from backends import Config, build_configs

from t4_devkit.pack import select_codecs

WARM_READ_REPS = 3
COLD_READ_REPS = 2


def store_bytes(path: Path) -> int:
    """Bytes on disk, whether the store is a single file or a directory tree."""
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def store_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]


def evict(path: Path) -> None:
    """Drop a store's pages from the page cache.

    Flushing first matters: POSIX_FADV_DONTNEED skips dirty pages, so without the fsync a
    "cold" read would quietly still be served from memory.
    """
    for file in store_files(path):
        fd = os.open(file, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def median_time(
    fn: Callable[[], object], reps: int, before: Callable[[], None] | None = None
) -> float:
    times = []
    for _ in range(reps):
        if before is not None:
            before()
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def reset(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def run_one(config: Config, raw: bytes, points: np.ndarray, workdir: Path) -> dict:
    num_feats = points.shape[1]
    path = workdir / f"store{config.suffix}"

    reset(path)
    write_s = median_time(lambda: config.write(points, path), 1)
    size = store_bytes(path)

    restored = config.read_full(path, num_feats)
    if np.ascontiguousarray(restored, dtype=np.float32).tobytes() != raw:
        reset(path)
        raise RuntimeError("not lossless")

    warm_full = median_time(lambda: config.read_full(path, num_feats), WARM_READ_REPS)
    warm_col = median_time(lambda: config.read_col(path, 0), WARM_READ_REPS)
    cold_full = median_time(
        lambda: config.read_full(path, num_feats), COLD_READ_REPS, before=lambda: evict(path)
    )
    reset(path)

    raw_mb = len(raw) / 1e6
    return {
        "config": config.name,
        "library": config.library,
        "family": config.family,
        "algo": config.algo,
        "shuffle": config.shuffle,
        "level": config.level,
        "elegant": config.elegant,
        "note": config.note,
        "raw_bytes": len(raw),
        "stored_bytes": size,
        "ratio": len(raw) / size,
        "write_s": write_s,
        "write_mbps": raw_mb / write_s,
        "read_warm_s": warm_full,
        "read_warm_mbps": raw_mb / warm_full,
        "read_cold_s": cold_full,
        "read_cold_mbps": raw_mb / cold_full,
        "read_col_s": warm_col,
    }


def load_frame(entry: dict) -> tuple[bytes, np.ndarray]:
    raw = Path(entry["local"]).read_bytes()
    points = np.frombuffer(raw, dtype=np.float32).reshape(-1, entry["num_pts_feats"])
    return raw, points


def smoke(configs: list[Config], entry: dict, workdir: Path) -> list[Config]:
    """Run every config once and keep only the ones that work and are lossless."""
    raw, points = load_frame(entry)
    # A small slice keeps the check quick while still exercising the real code path.
    points = np.ascontiguousarray(points[:50_000])
    raw = points.tobytes()

    good: list[Config] = []
    for config in configs:
        try:
            run_one(config, raw, points, workdir)
            good.append(config)
        except Exception as exc:  # noqa: BLE001
            print(f"  DROP {config.name}: {type(exc).__name__}: {exc}")
    print(f"smoke: {len(good)}/{len(configs)} configs usable")
    return good


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", type=Path, default=Path(__file__).parent / "staged.json")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results.jsonl")
    parser.add_argument("--limit-frames", type=int, default=0, help="0 = all")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--workdir", type=Path, default=Path.home() / ".cache" / "t4pack-bench" / "work"
    )
    args = parser.parse_args()

    manifest = json.loads(args.staged.read_text())
    frames = manifest["frames"]
    if args.limit_frames:
        frames = frames[: args.limit_frames]

    args.workdir.mkdir(parents=True, exist_ok=True)
    configs = build_configs()
    print(f"{len(configs)} configs declared")

    configs = smoke(configs, frames[0], args.workdir)
    if args.smoke_only:
        return

    # Warm up once at full frame size so one-off costs (HDF5 filter plugin loading, lazy
    # imports) land outside the measurements.
    raw0, pts0 = load_frame(frames[0])
    for config in configs:
        run_one(config, raw0, pts0, args.workdir)

    started = time.time()
    with open(args.out, "w") as sink:
        for fi, frame in enumerate(frames):
            raw, points = load_frame(frame)
            chosen = select_codecs(points, None)
            for config in configs:
                try:
                    record = run_one(config, raw, points, args.workdir)
                except Exception as exc:  # noqa: BLE001
                    record = {"config": config.name, "error": f"{type(exc).__name__}: {exc}"}
                record.update(
                    {
                        "frame": frame["frame"],
                        "db": frame["db"],
                        "uuid": frame["uuid"],
                        "n_points": frame["n_points"],
                        "t4pack_codecs": ",".join(chosen),
                    }
                )
                sink.write(json.dumps(record) + "\n")
            sink.flush()
            elapsed = time.time() - started
            per_frame = elapsed / (fi + 1)
            print(
                f"[{fi + 1}/{len(frames)}] {frame['db']}/{frame['frame']} "
                f"{len(raw) / 1e6:.1f}MB  elapsed={elapsed / 60:.1f}m "
                f"eta={per_frame * (len(frames) - fi - 1) / 60:.1f}m",
                flush=True,
            )

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
