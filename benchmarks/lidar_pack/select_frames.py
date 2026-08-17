"""Pick the fixed frame sample used by every benchmark run.

Run once. The output ``frames.yaml`` pins dataset UUIDs and frame indices so that later
sweeps compare codecs on identical bytes rather than on a fresh random draw.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path("/mnt/qnapdata/t4dataset")

# Chosen to span several release versions of each vehicle generation rather than
# concentrating on one collection campaign.
J6GEN2_DBS = [
    "db_j6gen2_v1",
    "db_j6gen2_v2",
    "db_j6gen2_v3",
    "db_j6gen2_v4",
    "db_j6gen2_v5",
    "db_j6gen2_v6",
    "db_j6gen2_v7",
    "db_j6gen2_v8",
]
JPNTAXIGEN2_DBS = ["db_jpntaxigen2_v1", "db_jpntaxigen2_v2"]

SENSOR = "LIDAR_CONCAT"


def lidar_dir(uuid_dir: Path) -> Path | None:
    """Return the LIDAR_CONCAT directory inside a dataset, if it holds frames."""
    try:
        versions = sorted(p for p in uuid_dir.iterdir() if p.is_dir())
    except OSError:
        return None
    for version in versions:
        candidate = version / "data" / SENSOR
        if candidate.is_dir():
            try:
                next(candidate.glob("*.pcd.bin"))
            except (StopIteration, OSError):
                continue
            return candidate
    return None


def probe_stride(frame: Path) -> int | None:
    """Infer how many float32 fields per point a frame uses.

    A frame is accepted only when its size divides evenly by a plausible stride, which
    keeps malformed or differently-typed files out of the sample.
    """
    size = frame.stat().st_size
    if size == 0:
        return None
    for num_feats in (5, 4, 6, 3):
        if size % (4 * num_feats) == 0:
            return num_feats
    return None


def pick_datasets(db: str, want: int, scan_limit: int, rng: random.Random) -> list[dict]:
    """Find up to ``want`` populated datasets inside one db directory."""
    db_dir = ROOT / db
    try:
        uuids = sorted(p.name for p in db_dir.iterdir() if p.is_dir())
    except OSError:
        print(f"  {db}: unreadable, skipping")
        return []

    rng.shuffle(uuids)
    found: list[dict] = []
    for uuid in uuids[:scan_limit]:
        ldir = lidar_dir(db_dir / uuid)
        if ldir is None:
            continue
        frames = sorted(ldir.glob("*.pcd.bin"))
        if len(frames) < 20:
            continue
        num_feats = probe_stride(frames[0])
        if num_feats is None:
            continue
        found.append(
            {
                "db": db,
                "uuid": uuid,
                "version": ldir.parent.parent.name,
                "n_frames_total": len(frames),
                "num_pts_feats": num_feats,
            }
        )
        print(
            f"  {db}/{uuid[:8]} v={ldir.parent.parent.name} "
            f"frames={len(frames)} feats={num_feats}"
        )
        if len(found) >= want:
            break
    return found


def sample_frames(entry: dict, per_dataset: int) -> list[str]:
    """Take frames evenly spaced through a sequence.

    Even spacing samples the whole drive -- start, middle and end -- instead of a single
    contiguous stretch that could be atypically empty or dense.
    """
    ldir = ROOT / entry["db"] / entry["uuid"] / entry["version"] / "data" / SENSOR
    frames = sorted(p.name for p in ldir.glob("*.pcd.bin"))
    total = len(frames)
    take = min(per_dataset, total)
    step = total / take
    picked = [frames[min(int(i * step), total - 1)] for i in range(take)]
    return sorted(set(picked))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--j6gen2-datasets", type=int, default=8)
    parser.add_argument("--jpntaxigen2-datasets", type=int, default=3)
    parser.add_argument("--frames-per-dataset", type=int, default=8)
    parser.add_argument("--scan-limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "frames.json")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    selected: list[dict] = []
    print("scanning j6gen2 ...")
    per_db = max(1, args.j6gen2_datasets // len(J6GEN2_DBS))
    for db in J6GEN2_DBS:
        if len([e for e in selected if "j6gen2" in e["db"]]) >= args.j6gen2_datasets:
            break
        selected += pick_datasets(db, per_db, args.scan_limit, rng)

    print("scanning jpntaxigen2 ...")
    for db in JPNTAXIGEN2_DBS:
        got = len([e for e in selected if "jpntaxigen2" in e["db"]])
        if got >= args.jpntaxigen2_datasets:
            break
        selected += pick_datasets(db, args.jpntaxigen2_datasets - got, args.scan_limit, rng)

    print("sampling frames ...")
    total_frames = 0
    for entry in selected:
        entry["frames"] = sample_frames(entry, args.frames_per_dataset)
        total_frames += len(entry["frames"])

    config = {
        "seed": args.seed,
        "root": str(ROOT),
        "sensor": SENSOR,
        "frames_per_dataset": args.frames_per_dataset,
        "n_datasets": len(selected),
        "n_frames": total_frames,
        "datasets": selected,
    }
    args.out.write_text(json.dumps(config, indent=2) + "\n")
    print(f"\nwrote {args.out}: {len(selected)} datasets, {total_frames} frames")


if __name__ == "__main__":
    main()
