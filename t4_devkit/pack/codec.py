from __future__ import annotations

import binascii
from typing import TYPE_CHECKING

import numpy as np
import zstandard as zstd

if TYPE_CHECKING:
    from t4_devkit.typing import NDArrayFloat

__all__ = [
    "DEFAULT_FIELD_NAMES",
    "DEFAULT_LEVEL",
    "DEFAULT_NUM_PTS_FEATS",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "LEGACY_FORMAT_VERSION",
    "MAGIC",
    "FieldCodec",
    "decode_frame",
    "encode_frame",
    "frame_crc32",
    "required_format_version",
    "select_codecs",
]

MAGIC = b"T4PACK\x00\x01"
"""Magic bytes written at both the head and the tail of a pack file."""

FORMAT_NAME = "t4pack"

LEGACY_FORMAT_VERSION = 1
"""Version using only the ``f4s`` / ``u1`` / ``i1`` codecs. Readable by the original packer."""

FORMAT_VERSION = 2
"""Version that additionally allows the 16-bit integer codecs."""

DEFAULT_FIELD_NAMES = ("x", "y", "z", "intensity", "ring")
"""Field layout of a T4 ``LIDAR_CONCAT`` frame."""

DEFAULT_NUM_PTS_FEATS = len(DEFAULT_FIELD_NAMES)

DEFAULT_LEVEL = 19
"""Default zstd level. High effort is intended: frames are written once and read for years."""


class FieldCodec:
    """Per-field storage codecs, recorded per frame in the index.

    The codec is chosen from the data, not from a field's position, so adding a field or
    widening one needs no change here.

    Attributes:
        SHUFFLED_F32 (str): float32 kept intact, stored as four byte planes.
        U8 (str): values proven to be integers in ``[0, 255]``.
        I8 (str): values proven to be integers in ``[-128, 127]``.
        U16 (str): values proven to be integers in ``[0, 65535]``.
        I16 (str): values proven to be integers in ``[-32768, 32767]``.
    """

    SHUFFLED_F32 = "f4s"
    U8 = "u1"
    I8 = "i1"
    U16 = "u2"
    I16 = "i2"


_LEGACY_CODECS = frozenset({FieldCodec.SHUFFLED_F32, FieldCodec.U8, FieldCodec.I8})

_INT_CODECS: dict[str, tuple[int, int, np.dtype]] = {
    FieldCodec.U8: (0, 255, np.dtype(np.uint8)),
    FieldCodec.I8: (-128, 127, np.dtype(np.int8)),
    FieldCodec.U16: (0, 65535, np.dtype(np.uint16)),
    FieldCodec.I16: (-32768, 32767, np.dtype(np.int16)),
}

_COORDINATE_FIELDS = frozenset({"x", "y", "z"})

# Probe order pinned for these two names so that packing canonical T4 data reproduces existing
# packs byte for byte. Anything else is probed automatically.
_PREFERRED_PROBE: dict[str, tuple[str, ...]] = {
    "intensity": (FieldCodec.U8,),
    "ring": (FieldCodec.I8,),
}

_AUTO_PROBE = (FieldCodec.U8, FieldCodec.I8, FieldCodec.U16, FieldCodec.I16)


def _shuffle_f32(column: NDArrayFloat) -> bytes:
    """Regroup a float32 column by byte position: all byte-0s, then all byte-1s, and so on.

    Within a frame the sign/exponent byte is nearly constant while the low mantissa bytes are
    noise. Interleaved, the compressible byte is buried among incompressible ones; separated,
    only the noise costs full price. Equivalent to the blosc and HDF5 ``SHUFFLE`` filters.

    Args:
        column (NDArrayFloat): One float32 field of a frame, shape ``(N,)``.

    Returns:
        bytes: ``4 * N`` bytes: four planes of ``N`` bytes each.
    """
    as_bytes = np.ascontiguousarray(column).view(np.uint8).reshape(-1, 4)
    return np.ascontiguousarray(as_bytes.T).tobytes()


def _unshuffle_f32(buffer: bytes, num_points: int) -> NDArrayFloat:
    """Invert :func:`_shuffle_f32`.

    Args:
        buffer (bytes): Exactly ``4 * num_points`` shuffled bytes.
        num_points (int): Number of values encoded.

    Returns:
        NDArrayFloat: The original float32 values, shape ``(num_points,)``.
    """
    planes = np.frombuffer(buffer, dtype=np.uint8).reshape(4, num_points)
    return np.ascontiguousarray(planes.T).reshape(-1).view(np.float32)


def _fits(column: NDArrayFloat, low: int, high: int) -> bool:
    """Check that every value is a whole number inside an inclusive range.

    One fractional or out-of-range value disqualifies the field for this frame, which is what
    keeps the narrowing lossless rather than a bet.

    Args:
        column (NDArrayFloat): Field values.
        low (int): Inclusive lower bound.
        high (int): Inclusive upper bound.

    Returns:
        bool: True only if the field can be narrowed without losing information.
    """
    if column.size == 0:
        return False
    return bool(np.all((column >= low) & (column <= high) & (column == np.floor(column))))


def _select_codec(name: str | None, index: int, column: NDArrayFloat) -> str:
    """Pick the storage codec for one field.

    Args:
        name (str | None): Field name, when the layout is known.
        index (int): Field position within a point, used when names are unavailable.
        column (NDArrayFloat): Field values for the whole frame.

    Returns:
        str: One of the :class:`FieldCodec` values.
    """
    # Coordinates are never narrowed: the full mantissa carries real information.
    if name in _COORDINATE_FIELDS or (name is None and index < 3):
        return FieldCodec.SHUFFLED_F32

    probe = _PREFERRED_PROBE.get(name or "", _AUTO_PROBE)
    for codec in probe:
        low, high, _ = _INT_CODECS[codec]
        if _fits(column, low, high):
            return codec
    return FieldCodec.SHUFFLED_F32


def select_codecs(points: NDArrayFloat, field_names: tuple[str, ...] | None = None) -> list[str]:
    """Choose a codec for every field of a frame.

    Args:
        points (NDArrayFloat): Frame in the shape ``(N, F)``.
        field_names (tuple[str, ...] | None): Field names, when known. When None, the first
            three fields are treated as coordinates and the rest are probed automatically.

    Returns:
        list[str]: One codec per field, in field order.
    """
    num_fields = points.shape[1]
    return [
        _select_codec(
            field_names[i] if field_names is not None and i < len(field_names) else None,
            i,
            points[:, i],
        )
        for i in range(num_fields)
    ]


def required_format_version(codecs: list[str]) -> int:
    """Lowest format version able to decode the given codecs.

    A file declares version 2 only when the data actually needed a 16-bit codec, so canonical
    T4 frames stay readable by version-1 readers instead of failing or being misread.

    Args:
        codecs (list[str]): Codecs used anywhere in the file.

    Returns:
        int: :data:`LEGACY_FORMAT_VERSION` or :data:`FORMAT_VERSION`.
    """
    return (
        LEGACY_FORMAT_VERSION
        if all(codec in _LEGACY_CODECS for codec in codecs)
        else FORMAT_VERSION
    )


def frame_crc32(raw: bytes) -> int:
    """Checksum of the original frame bytes.

    Stored in the index so a pack stays verifiable once the source files are gone.

    Args:
        raw (bytes): Original ``.pcd.bin`` contents.

    Returns:
        int: CRC32 of the input.
    """
    return binascii.crc32(raw)


def encode_frame(
    raw: bytes,
    level: int = DEFAULT_LEVEL,
    num_pts_feats: int = DEFAULT_NUM_PTS_FEATS,
    field_names: tuple[str, ...] | None = DEFAULT_FIELD_NAMES,
) -> tuple[bytes, list[str], int]:
    """Compress one raw frame.

    Bytes are rearranged so similar values become adjacent, then compressed as one zstd
    stream. Frames are independent so that a random single-frame read stays cheap.

    Args:
        raw (bytes): Contents of one ``.pcd.bin`` file.
        level (int): zstd compression level.
        num_pts_feats (int): Number of float32 fields per point.
        field_names (tuple[str, ...] | None): Field names, used only to pin the probe order for
            known fields. None still yields a correct, occasionally larger, result.

    Returns:
        tuple[bytes, list[str], int]: The compressed blob, the codec chosen for each field,
            and the number of points.

    Raises:
        ValueError: If the input length is not a whole number of points.
    """
    stride = 4 * num_pts_feats
    if len(raw) % stride:
        raise ValueError(
            f"File size {len(raw)} is not a multiple of {stride} bytes "
            f"({num_pts_feats} float32 fields per point)"
        )

    points = np.frombuffer(raw, dtype=np.float32).reshape(-1, num_pts_feats)
    codecs = select_codecs(points, field_names)

    parts: list[bytes] = []
    for index, codec in enumerate(codecs):
        column = points[:, index]
        if codec == FieldCodec.SHUFFLED_F32:
            parts.append(_shuffle_f32(column))
        else:
            parts.append(column.astype(_INT_CODECS[codec][2]).tobytes())

    blob = zstd.ZstdCompressor(level=level).compress(b"".join(parts))
    return blob, codecs, points.shape[0]


def decode_frame(blob: bytes, codecs: list[str], num_points: int) -> NDArrayFloat:
    """Decompress one frame back to its point array.

    Args:
        blob (bytes): Compressed frame as written by :func:`encode_frame`.
        codecs (list[str]): Per-field codecs recorded in the index.
        num_points (int): Number of points in the frame.

    Returns:
        NDArrayFloat: Points in the shape ``(num_points, len(codecs))``, float32. Its bytes
            reproduce the original file exactly.

    Raises:
        ValueError: If a codec is unknown, or the payload does not match the declared layout.
    """
    buffer = zstd.ZstdDecompressor().decompress(blob)
    out = np.empty((num_points, len(codecs)), dtype=np.float32)

    pos = 0
    for index, codec in enumerate(codecs):
        if codec == FieldCodec.SHUFFLED_F32:
            size = 4 * num_points
            out[:, index] = _unshuffle_f32(buffer[pos : pos + size], num_points)
        elif codec in _INT_CODECS:
            dtype = _INT_CODECS[codec][2]
            size = dtype.itemsize * num_points
            out[:, index] = np.frombuffer(buffer[pos : pos + size], dtype=dtype)
        else:
            raise ValueError(f"Unknown field codec: {codec!r}")
        pos += size

    if pos != len(buffer):
        raise ValueError(
            f"Frame payload has {len(buffer) - pos} unexpected trailing bytes "
            f"(consumed {pos} of {len(buffer)})"
        )
    return out
