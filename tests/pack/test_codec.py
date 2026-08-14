from __future__ import annotations

import numpy as np
import pytest

from t4_devkit.pack import (
    DEFAULT_FIELD_NAMES,
    FORMAT_VERSION,
    LEGACY_FORMAT_VERSION,
    FieldCodec,
    decode_frame,
    encode_frame,
    required_format_version,
    select_codecs,
)


def make_frame(num_points: int = 512, seed: int = 0) -> np.ndarray:
    """Build a frame shaped like real T4 LiDAR data.

    Coordinates share a magnitude, as they do within one sweep, and intensity/ring hold small
    integers -- the properties the codec relies on.
    """
    rng = np.random.default_rng(seed)
    frame = np.empty((num_points, 5), dtype=np.float32)
    frame[:, 0] = rng.uniform(-80.0, 80.0, num_points)
    frame[:, 1] = rng.uniform(-80.0, 80.0, num_points)
    frame[:, 2] = rng.uniform(-3.0, 12.0, num_points)
    frame[:, 3] = rng.integers(0, 256, num_points)
    frame[:, 4] = rng.integers(0, 128, num_points)
    return frame


def test_roundtrip_is_byte_exact() -> None:
    frame = make_frame()
    raw = frame.tobytes()

    blob, codecs, num_points = encode_frame(raw)
    decoded = decode_frame(blob, codecs, num_points)

    assert num_points == frame.shape[0]
    assert decoded.tobytes() == raw
    np.testing.assert_array_equal(decoded, frame)


def test_canonical_layout_uses_legacy_codecs() -> None:
    """Canonical T4 data must stay readable by the packs already written."""
    _, codecs, _ = encode_frame(make_frame().tobytes())

    assert codecs == [
        FieldCodec.SHUFFLED_F32,
        FieldCodec.SHUFFLED_F32,
        FieldCodec.SHUFFLED_F32,
        FieldCodec.U8,
        FieldCodec.I8,
    ]
    assert required_format_version(codecs) == LEGACY_FORMAT_VERSION


def test_compresses_meaningfully() -> None:
    raw = make_frame(num_points=20000).tobytes()
    blob, _, _ = encode_frame(raw)
    assert len(blob) < len(raw)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([0.0, 128.0, 255.0], dtype=np.float32), FieldCodec.U8),
        (np.array([-5.0, 0.0, 127.0], dtype=np.float32), FieldCodec.I8),
        (np.array([0.0, 300.0, 65535.0], dtype=np.float32), FieldCodec.U16),
        (np.array([-300.0, 0.0, 300.0], dtype=np.float32), FieldCodec.I16),
        (np.array([0.5, 1.5, 2.5], dtype=np.float32), FieldCodec.SHUFFLED_F32),
        (np.array([0.0, 1e9, 2e9], dtype=np.float32), FieldCodec.SHUFFLED_F32),
    ],
)
def test_unknown_field_is_probed_automatically(values: np.ndarray, expected: str) -> None:
    """An added field needs no code change: the codec follows from the data."""
    frame = np.zeros((values.size, 6), dtype=np.float32)
    frame[:, 5] = values

    codecs = select_codecs(frame, DEFAULT_FIELD_NAMES)

    assert codecs[5] == expected


def test_wide_extra_field_bumps_version_and_still_roundtrips() -> None:
    frame = np.zeros((4, 6), dtype=np.float32)
    frame[:, 5] = np.array([0.0, 1000.0, 40000.0, 65535.0], dtype=np.float32)
    raw = frame.tobytes()

    blob, codecs, num_points = encode_frame(raw, num_pts_feats=6, field_names=None)

    assert FieldCodec.U16 in codecs
    assert required_format_version(codecs) == FORMAT_VERSION
    assert decode_frame(blob, codecs, num_points).tobytes() == raw


def test_fractional_intensity_falls_back_to_float() -> None:
    """A value that does not fit must cost size, never accuracy."""
    frame = make_frame(num_points=64)
    frame[7, 3] = 12.5
    raw = frame.tobytes()

    blob, codecs, num_points = encode_frame(raw)

    assert codecs[3] == FieldCodec.SHUFFLED_F32
    assert decode_frame(blob, codecs, num_points).tobytes() == raw


def test_out_of_range_ring_falls_back_to_float() -> None:
    frame = make_frame(num_points=64)
    frame[3, 4] = 200.0  # beyond int8
    raw = frame.tobytes()

    blob, codecs, num_points = encode_frame(raw)

    assert codecs[4] == FieldCodec.SHUFFLED_F32
    assert decode_frame(blob, codecs, num_points).tobytes() == raw


def test_negative_zero_survives() -> None:
    """-0.0 and 0.0 are equal numerically but differ in bytes; lossless means byte-level."""
    frame = make_frame(num_points=8)
    frame[0, 0] = -0.0
    frame[1, 0] = 0.0
    raw = frame.tobytes()

    blob, codecs, num_points = encode_frame(raw)

    assert decode_frame(blob, codecs, num_points).tobytes() == raw


def test_nan_and_inf_survive() -> None:
    frame = make_frame(num_points=8)
    frame[0, 0] = np.nan
    frame[1, 1] = np.inf
    frame[2, 2] = -np.inf
    raw = frame.tobytes()

    blob, codecs, num_points = encode_frame(raw)

    assert decode_frame(blob, codecs, num_points).tobytes() == raw


def test_empty_frame_roundtrips() -> None:
    raw = np.zeros((0, 5), dtype=np.float32).tobytes()
    blob, codecs, num_points = encode_frame(raw)

    assert num_points == 0
    assert decode_frame(blob, codecs, num_points).tobytes() == raw


def test_bad_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="not a multiple"):
        encode_frame(b"\x00" * 21)


def test_unknown_codec_is_rejected() -> None:
    blob, codecs, num_points = encode_frame(make_frame(num_points=4).tobytes())
    codecs[0] = "nope"

    with pytest.raises(ValueError, match="Unknown field codec"):
        decode_frame(blob, codecs, num_points)


def test_truncated_payload_is_rejected() -> None:
    """A short payload must fail loudly rather than silently yield fewer points."""
    blob, codecs, num_points = encode_frame(make_frame(num_points=16).tobytes())

    with pytest.raises(ValueError):
        decode_frame(blob, codecs, num_points + 1)
