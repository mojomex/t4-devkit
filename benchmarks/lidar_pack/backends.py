"""Store backends and the config matrix for the single-frame codec benchmark.

Every store holds exactly one frame, because that is the granularity t4pack is built for:
each frame is an independent zstd stream so a random single-frame read stays cheap.

HDF5 and Zarr receive the frame split into one array per column, every column left as float32
exactly as it arrives. They are told nothing about which columns happen to hold small
integers, so the same code path works for any number and order of columns. t4pack, by
contrast, probes each column and narrows it when it provably fits a smaller integer type. That
difference in capability is part of what is being measured and is reported alongside the sizes.

Only lossless codecs are included. hdf5plugin also ships SZ, SZ3, ZFP and Sperr, and zarr ships
ZFPY, Quantize and BitRound; all of them are lossy and would fail the byte-for-byte check that
every config here has to pass.
"""

# ruff: noqa: E402 - the thread-count environment has to be set before the compression
# libraries are imported, so the imports below deliberately sit after that block.
from __future__ import annotations

import os

# Must precede the compression imports: all codecs are compared single-threaded, so throughput
# reflects the algorithm rather than how many cores a library grabs by default.
for _var in ("OMP_NUM_THREADS", "BLOSC_NTHREADS", "BLOSC2_NTHREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import binascii
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import h5py
import hdf5plugin
import numcodecs
import numpy as np
import zarr
import zstandard as zstd
from zarr.codecs import BloscCodec, GzipCodec, ZstdCodec

from t4_devkit.pack import PackReader, encode_frame

numcodecs.blosc.set_nthreads(1)

ZSTD_LEVELS = (3, 9, 19)
"""Real zstd levels, shared by t4pack, the HDF5 zstd filter and Zarr's ZstdCodec."""

BLOSC_ZSTD_LEVELS = (1, 5, 9)
"""Blosc clevel is its own 1-9 scale and cannot reach zstd 19, so it is swept separately."""

BLOSC_CNAMES = ("blosclz", "lz4", "lz4hc", "zlib", "zstd")
GZIP_LEVELS = (4, 9)

SHUFFLES = ("none", "byte", "bit")


@dataclass
class Config:
    name: str
    library: str
    family: str
    algo: str
    shuffle: str
    level: int | None
    suffix: str
    write: Callable[[np.ndarray, Path], None]
    read_full: Callable[[Path, int], np.ndarray]
    read_col: Callable[[Path, int], np.ndarray]
    elegant: bool = True
    note: str = ""
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# t4pack
# --------------------------------------------------------------------------------------

_PACK_MAGIC = b"T4PACK\x00\x01"


def t4pack_write(points: np.ndarray, path: Path, level: int) -> None:
    """Write a one-frame pack file.

    Assembled here rather than through ``pack_frames`` so the timing covers encode plus write
    only. The shipped writer additionally decodes every frame to prove it round-trips, which is
    a correctness feature the other two libraries do not offer and would distort a write-speed
    comparison. The result is a real pack file and is read back with the real reader.
    """
    raw = points.tobytes()
    blob, codecs, num_points = encode_frame(raw, level=level, num_pts_feats=points.shape[1])
    index = {
        "format": "t4pack",
        "version": 1 if set(codecs) <= {"f4s", "u1", "i1"} else 2,
        "n_frames": 1,
        "zstd_level": level,
        "num_pts_feats": points.shape[1],
        "frames": [
            {
                "name": "00000.pcd.bin",
                "n_points": num_points,
                "crc32": binascii.crc32(raw),
                "raw_size": len(raw),
                "dtypes": codecs,
                "offset": len(_PACK_MAGIC),
                "size": len(blob),
            }
        ],
    }
    index_blob = zstd.ZstdCompressor(level=19).compress(
        json.dumps(index, separators=(",", ":")).encode()
    )
    with open(path, "wb") as out:
        out.write(_PACK_MAGIC)
        out.write(blob)
        index_offset = out.tell()
        out.write(index_blob)
        out.write(struct.pack("<QQ", index_offset, len(index_blob)))
        out.write(_PACK_MAGIC)


def t4pack_read_full(path: Path, num_feats: int) -> np.ndarray:
    with PackReader(path) as reader:
        return reader.read_frame(0)


def t4pack_read_col(path: Path, col: int) -> np.ndarray:
    # A pack frame is one zstd stream, so one column costs a full frame decode. That is the
    # price of the design that makes whole-frame reads fast, and is measured as such.
    with PackReader(path) as reader:
        return reader.read_frame(0)[:, col]


# --------------------------------------------------------------------------------------
# HDF5
# --------------------------------------------------------------------------------------


def h5_write(points: np.ndarray, path: Path, opts: dict, native_shuffle: bool) -> None:
    n, num_feats = points.shape
    with h5py.File(path, "w") as handle:
        for i in range(num_feats):
            handle.create_dataset(
                f"f{i}",
                data=points[:, i],
                dtype="f4",
                chunks=(n,),
                shuffle=native_shuffle,
                **opts,
            )


def h5_read_full(path: Path, num_feats: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.column_stack([handle[f"f{i}"][:] for i in range(num_feats)])


def h5_read_col(path: Path, col: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return handle[f"f{col}"][:]


# --------------------------------------------------------------------------------------
# Zarr
# --------------------------------------------------------------------------------------


def zarr_write(points: np.ndarray, path: Path, compressors: list, filters: list) -> None:
    n, num_feats = points.shape
    group = zarr.open_group(store=str(path), mode="w", zarr_format=3)
    for i in range(num_feats):
        array = group.create_array(
            name=f"f{i}",
            shape=(n,),
            dtype="float32",
            chunks=(n,),
            filters=filters,
            compressors=compressors,
        )
        array[:] = points[:, i]


def zarr_read_full(path: Path, num_feats: int) -> np.ndarray:
    group = zarr.open_group(store=str(path), mode="r")
    return np.column_stack([group[f"f{i}"][:] for i in range(num_feats)])


def zarr_read_col(path: Path, col: int) -> np.ndarray:
    group = zarr.open_group(store=str(path), mode="r")
    return group[f"f{col}"][:]


def _zarr_shuffle_filter():
    """Byte shuffle as a standalone Zarr filter, so it can precede any compressor."""
    from zarr.codecs import Shuffle

    return Shuffle(elementsize=4)


# --------------------------------------------------------------------------------------
# config matrix
# --------------------------------------------------------------------------------------


def _h5_config(
    name: str,
    algo: str,
    family: str,
    shuffle: str,
    level: int | None,
    opts: dict,
    elegant: bool = True,
    note: str = "",
) -> Config:
    native = shuffle == "byte"
    return Config(
        name=name,
        library="hdf5",
        family=family,
        algo=algo,
        shuffle=shuffle,
        level=level,
        suffix=".h5",
        write=lambda p, path, o=opts, ns=native: h5_write(p, path, o, ns),
        read_full=h5_read_full,
        read_col=h5_read_col,
        elegant=elegant,
        note=note,
    )


def _zarr_config(
    name: str,
    algo: str,
    family: str,
    shuffle: str,
    level: int | None,
    compressors: list,
    elegant: bool = True,
    note: str = "",
) -> Config:
    # Zarr's Shuffle is a bytes-to-bytes codec, so it chains ahead of the compressor rather
    # than sitting in `filters` (which take array-to-array codecs).
    chain = ([_zarr_shuffle_filter()] if shuffle == "byte" else []) + compressors
    return Config(
        name=name,
        library="zarr",
        family=family,
        algo=algo,
        shuffle=shuffle,
        level=level,
        suffix=".zarr",
        write=lambda p, path, c=chain: zarr_write(p, path, c, []),
        read_full=zarr_read_full,
        read_col=zarr_read_col,
        elegant=elegant,
        note=note,
    )


def build_configs() -> list[Config]:
    configs: list[Config] = []

    # ---- family: zstd, level-matched across all three implementations -------------------
    for level in ZSTD_LEVELS:
        configs.append(
            Config(
                name=f"t4pack/zstd-{level}",
                library="t4pack",
                family="zstd",
                algo="zstd",
                shuffle="byte+narrow",
                level=level,
                suffix=".pack",
                write=lambda p, path, lv=level: t4pack_write(p, path, lv),
                read_full=t4pack_read_full,
                read_col=t4pack_read_col,
                note="byte shuffle is intrinsic; also narrows integral columns to u1/i1/u2/i2",
            )
        )

    for level in ZSTD_LEVELS:
        configs.append(
            _h5_config(
                f"hdf5/zstd-{level}/none",
                "zstd",
                "zstd",
                "none",
                level,
                dict(hdf5plugin.Zstd(clevel=level)),
            )
        )
        configs.append(
            _h5_config(
                f"hdf5/zstd-{level}/byte",
                "zstd",
                "zstd",
                "byte",
                level,
                dict(hdf5plugin.Zstd(clevel=level)),
            )
        )
        configs.append(
            _h5_config(
                f"hdf5/zstd-{level}/bit",
                "zstd",
                "zstd",
                "bit",
                level,
                dict(hdf5plugin.Bitshuffle(cname="zstd", clevel=level)),
            )
        )

    for level in ZSTD_LEVELS:
        configs.append(
            _zarr_config(
                f"zarr/zstd-{level}/none",
                "zstd",
                "zstd",
                "none",
                level,
                [ZstdCodec(level=level)],
            )
        )
        configs.append(
            _zarr_config(
                f"zarr/zstd-{level}/byte",
                "zstd",
                "zstd",
                "byte",
                level,
                [ZstdCodec(level=level)],
            )
        )
        # Zarr has no bitshuffle outside Blosc; that arm lives in the blosc family below.

    # ---- family: other standalone lossless codecs ---------------------------------------
    for shuffle in ("none", "byte"):
        for level in GZIP_LEVELS:
            configs.append(
                _h5_config(
                    f"hdf5/gzip-{level}/{shuffle}",
                    "gzip",
                    "classic",
                    shuffle,
                    level,
                    dict(compression="gzip", compression_opts=level),
                )
            )
            configs.append(
                _zarr_config(
                    f"zarr/gzip-{level}/{shuffle}",
                    "gzip",
                    "classic",
                    shuffle,
                    level,
                    [GzipCodec(level=level)],
                )
            )
        configs.append(
            _h5_config(
                f"hdf5/lzf/{shuffle}",
                "lzf",
                "classic",
                shuffle,
                None,
                dict(compression="lzf"),
                note="h5py builtin, no level knob; no Zarr counterpart",
            )
        )
        configs.append(
            _h5_config(
                f"hdf5/lz4/{shuffle}",
                "lz4",
                "classic",
                shuffle,
                None,
                dict(hdf5plugin.LZ4()),
            )
        )
        configs.append(
            _h5_config(
                f"hdf5/bzip2/{shuffle}",
                "bzip2",
                "classic",
                shuffle,
                9,
                dict(hdf5plugin.BZip2(blocksize=9)),
            )
        )
        from zarr.codecs import BZ2, LZ4, LZMA

        configs.append(
            _zarr_config(
                f"zarr/lz4/{shuffle}",
                "lz4",
                "classic",
                shuffle,
                None,
                [LZ4()],
            )
        )
        configs.append(
            _zarr_config(
                f"zarr/bzip2/{shuffle}",
                "bzip2",
                "classic",
                shuffle,
                9,
                [BZ2(level=9)],
            )
        )
        configs.append(
            _zarr_config(
                f"zarr/lzma/{shuffle}",
                "lzma",
                "classic",
                shuffle,
                None,
                [LZMA()],
                note="no hdf5plugin counterpart, so this arm is Zarr-only",
            )
        )

    configs.append(
        _h5_config(
            "hdf5/bitshuffle-lz4/bit",
            "lz4",
            "classic",
            "bit",
            None,
            dict(hdf5plugin.Bitshuffle(cname="lz4")),
        )
    )

    # ---- family: blosc meta-compressor, algo x shuffle ----------------------------------
    for cname in BLOSC_CNAMES:
        for shuffle in SHUFFLES:
            zarr_shuffle = {"none": "noshuffle", "byte": "shuffle", "bit": "bitshuffle"}[shuffle]
            h5_filter = {
                "none": hdf5plugin.Blosc2.NOFILTER,
                "byte": hdf5plugin.Blosc2.SHUFFLE,
                "bit": hdf5plugin.Blosc2.BITSHUFFLE,
            }[shuffle]
            levels = BLOSC_ZSTD_LEVELS if cname == "zstd" else (5,)
            for level in levels:
                configs.append(
                    Config(
                        name=f"hdf5/blosc2-{cname}-{level}/{shuffle}",
                        library="hdf5",
                        family="blosc",
                        algo=cname,
                        shuffle=shuffle,
                        level=level,
                        suffix=".h5",
                        write=(
                            lambda p, path, c=cname, lv=level, f=h5_filter: h5_write(
                                p,
                                path,
                                dict(hdf5plugin.Blosc2(cname=c, clevel=lv, filters=f)),
                                False,
                            )
                        ),
                        read_full=h5_read_full,
                        read_col=h5_read_col,
                        note="blosc clevel is a 1-9 scale of its own and is not comparable to a raw "
                        "zstd level",
                    )
                )
                configs.append(
                    Config(
                        name=f"zarr/blosc-{cname}-{level}/{shuffle}",
                        library="zarr",
                        family="blosc",
                        algo=cname,
                        shuffle=shuffle,
                        level=level,
                        suffix=".zarr",
                        write=(
                            lambda p, path, c=cname, lv=level, s=zarr_shuffle: zarr_write(
                                p, path, [BloscCodec(cname=c, clevel=lv, shuffle=s, typesize=4)], []
                            )
                        ),
                        read_full=zarr_read_full,
                        read_col=zarr_read_col,
                        note="blosc clevel is a 1-9 scale of its own and is not comparable to a raw "
                        "zstd level"
                        + ("; only route to bitshuffle in Zarr" if shuffle == "bit" else ""),
                        elegant=True,
                    )
                )

    return configs
