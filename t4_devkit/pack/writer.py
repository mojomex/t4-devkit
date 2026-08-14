from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import zstandard as zstd

from .codec import (
    DEFAULT_FIELD_NAMES,
    DEFAULT_LEVEL,
    DEFAULT_NUM_PTS_FEATS,
    FORMAT_NAME,
    MAGIC,
    decode_frame,
    encode_frame,
    frame_crc32,
    required_format_version,
)

if TYPE_CHECKING:
    from t4_devkit.typing import PathLike

__all__ = ["FRAME_SUFFIX", "pack_directory", "pack_frames", "unpack_to_directory"]

FRAME_SUFFIX = ".pcd.bin"
"""Suffix of the raw frame files a pack replaces."""


class RoundTripError(RuntimeError):
    """Raised when a frame does not decode back to the bytes it was made from."""


def _encode_and_check(
    raw: bytes,
    name: str,
    level: int,
    num_pts_feats: int,
    field_names: tuple[str, ...] | None,
) -> dict:
    """Compress one frame and prove it decodes back byte for byte.

    Checking here, before anything is written, is what stops a defective pack reaching disk.

    Args:
        raw (bytes): Original frame contents.
        name (str): Original file name.
        level (int): zstd level.
        num_pts_feats (int): Number of float32 fields per point.
        field_names (tuple[str, ...] | None): Field names, when known.

    Returns:
        dict: Everything the index needs for this frame, plus its blob under ``"blob"``.

    Raises:
        RoundTripError: If decoding the blob does not reproduce ``raw`` exactly.
    """
    blob, codecs, num_points = encode_frame(raw, level, num_pts_feats, field_names)
    if decode_frame(blob, codecs, num_points).tobytes() != raw:
        raise RoundTripError(f"{name}: frame does not decode back to its original bytes")
    return {
        "name": name,
        "blob": blob,
        "n_points": num_points,
        "crc32": frame_crc32(raw),
        "raw_size": len(raw),
        "dtypes": codecs,
    }


def pack_frames(
    frames: list[tuple[str, bytes]],
    out_path: PathLike,
    level: int = DEFAULT_LEVEL,
    workers: int = 16,
    num_pts_feats: int = DEFAULT_NUM_PTS_FEATS,
    field_names: tuple[str, ...] | None = DEFAULT_FIELD_NAMES,
    source_dir: str | None = None,
) -> dict:
    """Write named frames into one pack file.

    Built under a temporary name and renamed only once complete, so an interrupted run leaves
    a stray temp file rather than a half-valid pack.

    Args:
        frames (list[tuple[str, bytes]]): ``(file name, contents)`` pairs, in the order they
            should be stored.
        out_path (PathLike): Destination path.
        level (int): zstd level.
        workers (int): Threads used for compression.
        num_pts_feats (int): Number of float32 fields per point.
        field_names (tuple[str, ...] | None): Field names to record in the index.
        source_dir (str | None): Optional note recorded in the index. Leave unset to keep the
            file free of environment-specific paths.

    Returns:
        dict: Summary with ``n_frames``, ``raw_bytes``, ``packed_bytes``, ``ratio`` and
            ``version``.

    Raises:
        ValueError: If ``frames`` is empty.
        RoundTripError: If any frame fails its byte-for-byte check.
    """
    if not frames:
        raise ValueError("no frames to pack")

    return _write_pack(
        [(name, lambda raw=raw: raw) for name, raw in frames],
        out_path,
        level=level,
        workers=workers,
        num_pts_feats=num_pts_feats,
        field_names=field_names,
        source_dir=source_dir,
    )


def _write_pack(
    items: list[tuple[str, Callable[[], bytes]]],
    out_path: PathLike,
    level: int,
    workers: int,
    num_pts_feats: int,
    field_names: tuple[str, ...] | None,
    source_dir: str | None,
) -> dict:
    """Encode every item and assemble the file.

    Each item supplies its bytes through a callable so that a frame read from disk is loaded
    inside the worker and freed as soon as it is encoded, instead of holding every raw frame in
    memory at once.
    """
    out_path = Path(out_path)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        records = list(
            executor.map(
                lambda item: _encode_and_check(
                    item[1](), item[0], level, num_pts_feats, field_names
                ),
                items,
            )
        )

    all_codecs = [codec for record in records for codec in record["dtypes"]]
    version = required_format_version(all_codecs)

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as out:
        out.write(MAGIC)
        for record in records:
            blob = record.pop("blob")
            record["offset"] = out.tell()
            record["size"] = len(blob)
            out.write(blob)

        index = {
            "format": FORMAT_NAME,
            "version": version,
            "n_frames": len(records),
            "zstd_level": level,
            "num_pts_feats": num_pts_feats,
            "frames": records,
        }
        if field_names is not None:
            index["fields"] = list(field_names)
        if source_dir is not None:
            index["source_dir"] = source_dir

        index_blob = zstd.ZstdCompressor(level=DEFAULT_LEVEL).compress(
            json.dumps(index, separators=(",", ":")).encode()
        )
        index_offset = out.tell()
        out.write(index_blob)
        out.write(struct.pack("<QQ", index_offset, len(index_blob)))
        out.write(MAGIC)

    os.replace(tmp_path, out_path)

    raw_bytes = sum(record["raw_size"] for record in records)
    packed_bytes = out_path.stat().st_size
    return {
        "n_frames": len(records),
        "raw_bytes": raw_bytes,
        "packed_bytes": packed_bytes,
        "ratio": raw_bytes / packed_bytes,
        "version": version,
    }


def pack_directory(
    src_dir: PathLike,
    out_path: PathLike,
    level: int = DEFAULT_LEVEL,
    workers: int = 16,
    num_pts_feats: int = DEFAULT_NUM_PTS_FEATS,
    field_names: tuple[str, ...] | None = DEFAULT_FIELD_NAMES,
) -> dict:
    """Pack every raw frame in a directory into one file.

    Frames are stored in sorted file-name order, so packing the same directory twice is
    deterministic.

    Args:
        src_dir (PathLike): Directory of ``*.pcd.bin`` files, e.g. a ``LIDAR_CONCAT`` folder.
        out_path (PathLike): Destination path.
        level (int): zstd level.
        workers (int): Threads used for compression.
        num_pts_feats (int): Number of float32 fields per point.
        field_names (tuple[str, ...] | None): Field names to record in the index.

    Returns:
        dict: Summary as returned by :func:`pack_frames`.

    Raises:
        FileNotFoundError: If the directory holds no matching frame files.
    """
    src_dir = Path(src_dir)
    paths = sorted(src_dir.glob(f"*{FRAME_SUFFIX}"))
    if not paths:
        raise FileNotFoundError(f"no *{FRAME_SUFFIX} files under {src_dir}")

    return _write_pack(
        [(path.name, path.read_bytes) for path in paths],
        out_path,
        level=level,
        workers=workers,
        num_pts_feats=num_pts_feats,
        field_names=field_names,
        source_dir=None,
    )


def unpack_to_directory(pack_path: PathLike, out_dir: PathLike, workers: int = 8) -> int:
    """Reconstruct the original frame files from a pack.

    Each checksum is re-checked as the frame is written, so a corrupted pack fails instead of
    quietly producing bad files.

    Args:
        pack_path (PathLike): Pack file to read.
        out_dir (PathLike): Directory to write the frames into. Created if absent.
        workers (int): Threads used for decoding.

    Returns:
        int: Number of frames written.

    Raises:
        RoundTripError: If any frame's checksum does not match.
    """
    from .reader import PackReader

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with PackReader(pack_path) as reader:

        def write_one(index: int) -> None:
            data = reader.frame_bytes(index)
            record = reader.frames[index]
            if frame_crc32(data) != record["crc32"]:
                raise RoundTripError(
                    f"{pack_path}: checksum mismatch reconstructing {record['name']}"
                )
            (out_dir / record["name"]).write_bytes(data)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            list(executor.map(write_one, range(reader.num_frames)))
        return reader.num_frames
