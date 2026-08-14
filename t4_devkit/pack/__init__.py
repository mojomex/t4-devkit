"""Lossless container for T4 LiDAR frames.

A scene's ``data/LIDAR_CONCAT/`` directory of ``.pcd.bin`` files is replaced by a single
``data/LIDAR_CONCAT.pack``, about 2.6x smaller, from which every original file is reproduced
byte for byte.

Bytes are regrouped so similar values become adjacent, then compressed with zstd; nothing is
approximated. See ``docs/schema/pack.md`` for the byte layout.

Examples:
    Read a frame, without caring whether the scene has been packed:

    >>> from t4_devkit.pack import load_frame
    >>> points = load_frame("<scene>/data/LIDAR_CONCAT/00000.pcd.bin")

    Pack a directory, then confirm it is intact:

    >>> from t4_devkit.pack import pack_directory, PackReader
    >>> pack_directory("<scene>/data/LIDAR_CONCAT", "<scene>/data/LIDAR_CONCAT.pack")
    >>> with PackReader("<scene>/data/LIDAR_CONCAT.pack") as reader:
    ...     assert reader.verify() == []
"""

from __future__ import annotations

from .codec import (
    DEFAULT_FIELD_NAMES,
    DEFAULT_LEVEL,
    DEFAULT_NUM_PTS_FEATS,
    FORMAT_NAME,
    FORMAT_VERSION,
    LEGACY_FORMAT_VERSION,
    MAGIC,
    FieldCodec,
    decode_frame,
    encode_frame,
    frame_crc32,
    required_format_version,
    select_codecs,
)
from .reader import PackReader
from .resolve import (
    PACK_SUFFIX,
    clear_pack_cache,
    frame_names,
    load_frame,
    open_pack,
    pack_path_for,
    resolve_frame_path,
)
from .writer import (
    FRAME_SUFFIX,
    RoundTripError,
    pack_directory,
    pack_frames,
    unpack_to_directory,
)

__all__ = [  # noqa: RUF022 - grouped by role, which reads better here than alphabetically
    # format
    "MAGIC",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "LEGACY_FORMAT_VERSION",
    "DEFAULT_FIELD_NAMES",
    "DEFAULT_NUM_PTS_FEATS",
    "DEFAULT_LEVEL",
    "FRAME_SUFFIX",
    "PACK_SUFFIX",
    "FieldCodec",
    # codec
    "encode_frame",
    "decode_frame",
    "select_codecs",
    "required_format_version",
    "frame_crc32",
    # write
    "pack_directory",
    "pack_frames",
    "unpack_to_directory",
    "RoundTripError",
    # read
    "PackReader",
    "load_frame",
    "open_pack",
    "clear_pack_cache",
    "pack_path_for",
    "resolve_frame_path",
    "frame_names",
]
