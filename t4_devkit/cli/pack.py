from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import typer

from t4_devkit.pack import (
    DEFAULT_LEVEL,
    DEFAULT_NUM_PTS_FEATS,
    PackReader,
    pack_directory,
    unpack_to_directory,
)

from .version import version_callback

cli = typer.Typer(
    name="t4pack",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
    pretty_exceptions_enable=False,
)


@cli.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show the application version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
) -> None:
    """Losslessly pack, verify and unpack T4 LiDAR frames."""


@cli.command()
def pack(
    src_dir: str = typer.Argument(..., help="Directory of *.pcd.bin frames to pack."),
    out_path: str = typer.Argument(..., help="Path of the .pack file to write."),
    level: int = typer.Option(DEFAULT_LEVEL, "-l", "--level", help="zstd compression level."),
    workers: int = typer.Option(16, "-j", "--workers", help="Number of compression threads."),
    num_pts_feats: int = typer.Option(
        DEFAULT_NUM_PTS_FEATS, "-f", "--num-pts-feats", help="float32 fields per point."
    ),
) -> None:
    """Pack a directory of frames. Every frame is byte-verified before the file is kept."""
    started = time.perf_counter()
    summary = pack_directory(
        src_dir, out_path, level=level, workers=workers, num_pts_feats=num_pts_feats
    )
    summary["elapsed_sec"] = round(time.perf_counter() - started, 2)
    typer.echo(json.dumps(summary, indent=2))


@cli.command()
def verify(
    pack_path: str = typer.Argument(..., help="Path of the .pack file to check."),
    src_dir: str | None = typer.Option(
        None,
        "-s",
        "--src-dir",
        help="Original frame directory. Without it, frames are checked against the "
        "checksums stored inside the pack.",
    ),
    workers: int = typer.Option(8, "-j", "--workers", help="Number of decode threads."),
) -> None:
    """Check a pack, either against the original files or against its own checksums."""
    with PackReader(pack_path) as reader:
        if src_dir is None:
            failed = reader.verify(workers=workers)
        else:
            source = Path(src_dir)
            failed = []
            for index in range(reader.num_frames):
                name = reader.frames[index]["name"]
                if reader.frame_bytes(index) != (source / name).read_bytes():
                    failed.append(name)

        checked_against = "stored checksums" if src_dir is None else src_dir
        typer.echo(
            f"verified {reader.num_frames} frames against {checked_against}: "
            f"{reader.num_frames - len(failed)} identical, {len(failed)} mismatched"
        )
        for name in failed:
            typer.echo(f"MISMATCH {name}", err=True)

    if failed:
        sys.exit(1)


@cli.command()
def unpack(
    pack_path: str = typer.Argument(..., help="Path of the .pack file to expand."),
    out_dir: str = typer.Argument(..., help="Directory to write the original frames into."),
    workers: int = typer.Option(8, "-j", "--workers", help="Number of decode threads."),
) -> None:
    """Reconstruct the original frame files, checksum-verified per frame."""
    written = unpack_to_directory(pack_path, out_dir, workers=workers)
    typer.echo(f"unpacked {written} frames to {out_dir}")


@cli.command()
def info(
    pack_path: str = typer.Argument(..., help="Path of the .pack file to describe."),
) -> None:
    """Report a pack's layout, size and compression ratio without decoding anything."""
    with PackReader(pack_path) as reader:
        typer.echo(
            json.dumps(
                {
                    "version": reader.index.get("version"),
                    "n_frames": reader.num_frames,
                    "fields": reader.field_names,
                    "num_pts_feats": reader.index.get("num_pts_feats"),
                    "zstd_level": reader.index.get("zstd_level"),
                    "n_points_total": sum(f["n_points"] for f in reader.frames),
                    "raw_bytes": reader.raw_bytes,
                    "packed_bytes": reader.packed_bytes,
                    "ratio": round(reader.compression_ratio, 4),
                },
                indent=2,
            )
        )


@cli.command()
def bench(
    pack_path: str = typer.Argument(..., help="Path of the .pack file to time."),
    frames: int = typer.Option(200, "-n", "--frames", help="How many frames to read."),
    workers: int = typer.Option(1, "-j", "--workers", help="Decode threads (1 = serial)."),
) -> None:
    """Measure read cost, which is what decides whether this is usable in a dataloader."""
    with PackReader(pack_path) as reader:
        count = min(frames, reader.num_frames)
        indices = list(range(count))

        started = time.perf_counter()
        decoded = reader.read_frames(indices, workers=workers)
        elapsed = time.perf_counter() - started

        points = sum(frame.shape[0] for frame in decoded)
        typer.echo(
            json.dumps(
                {
                    "frames": count,
                    "workers": workers,
                    "total_sec": round(elapsed, 3),
                    "ms_per_frame": round(elapsed / count * 1e3, 3),
                    "mpoints_per_sec": round(points / elapsed / 1e6, 1),
                    "note": "first run is cold-cache; repeat for the warm number",
                },
                indent=2,
            )
        )
