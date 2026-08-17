"""Copy the pinned frames from NFS to local disk.

The dataset root is an NFS4 mount. Timing reads and writes against it would measure the
network rather than the codecs, so every benchmark runs against this local copy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

STAGE_ROOT = Path.home() / ".cache" / "t4pack-bench" / "frames"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "frames.json")
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    root = Path(config["root"])
    sensor = config["sensor"]
    args.stage_root.mkdir(parents=True, exist_ok=True)

    manifest = []
    total = 0
    for entry in config["datasets"]:
        src_dir = root / entry["db"] / entry["uuid"] / entry["version"] / "data" / sensor
        for frame in entry["frames"]:
            # Flat, collision-free name: the source path is unique per frame.
            local_name = f"{entry['db']}__{entry['uuid']}__{frame}"
            dst = args.stage_root / local_name
            src = src_dir / frame
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copyfile(src, dst)
            size = dst.stat().st_size
            total += size
            manifest.append(
                {
                    "local": str(dst),
                    "db": entry["db"],
                    "uuid": entry["uuid"],
                    "frame": frame,
                    "num_pts_feats": entry["num_pts_feats"],
                    "size": size,
                    "n_points": size // (4 * entry["num_pts_feats"]),
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                }
            )
            print(f"  {local_name}  {size / 1e6:.2f} MB")

    out = args.config.parent / "staged.json"
    out.write_text(
        json.dumps({"stage_root": str(args.stage_root), "frames": manifest}, indent=2) + "\n"
    )
    print(f"\nstaged {len(manifest)} frames, {total / 1e9:.2f} GB -> {args.stage_root}")
    print(f"manifest: {out}")


if __name__ == "__main__":
    main()
