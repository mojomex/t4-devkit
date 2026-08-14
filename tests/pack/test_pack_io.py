from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from t4_devkit.pack import (
    LEGACY_FORMAT_VERSION,
    PackReader,
    clear_pack_cache,
    frame_names,
    load_frame,
    pack_directory,
    pack_path_for,
    resolve_frame_path,
    unpack_to_directory,
)

from .test_codec import make_frame

NUM_FRAMES = 5


@pytest.fixture
def lidar_dir(tmp_path: Path) -> Path:
    """A LIDAR_CONCAT directory holding frames of differing point counts."""
    directory = tmp_path / "data" / "LIDAR_CONCAT"
    directory.mkdir(parents=True)
    for index in range(NUM_FRAMES):
        frame = make_frame(num_points=100 + index * 37, seed=index)
        (directory / f"{index:05d}.pcd.bin").write_bytes(frame.tobytes())
    return directory


@pytest.fixture(autouse=True)
def _clear_cache():
    yield
    clear_pack_cache()


def test_pack_directory_reproduces_every_file(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "LIDAR_CONCAT.pack"
    summary = pack_directory(lidar_dir, pack_path)

    assert summary["n_frames"] == NUM_FRAMES
    assert summary["version"] == LEGACY_FORMAT_VERSION

    with PackReader(pack_path) as reader:
        assert reader.num_frames == NUM_FRAMES
        assert reader.field_names == ["x", "y", "z", "intensity", "ring"]
        for index, name in enumerate(reader.frame_names()):
            assert reader.frame_bytes(index) == (lidar_dir / name).read_bytes()


def test_frames_are_stored_in_sorted_order(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    with PackReader(pack_path) as reader:
        assert reader.frame_names() == sorted(reader.frame_names())


def test_stored_checksums_validate(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    with PackReader(pack_path) as reader:
        assert reader.verify() == []


def test_reported_ratio_matches_the_files(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    expected_raw = sum(p.stat().st_size for p in lidar_dir.glob("*.pcd.bin"))
    with PackReader(pack_path) as reader:
        assert reader.raw_bytes == expected_raw
        assert reader.packed_bytes == pack_path.stat().st_size
        assert reader.compression_ratio == pytest.approx(expected_raw / reader.packed_bytes)


def test_parallel_read_matches_serial(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    with PackReader(pack_path) as reader:
        serial = reader.read_frames(workers=1)
        parallel = reader.read_frames(workers=4)

    assert len(serial) == NUM_FRAMES
    for lhs, rhs in zip(serial, parallel):
        np.testing.assert_array_equal(lhs, rhs)


def test_lookup_by_name(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    with PackReader(pack_path) as reader:
        assert reader.index_of("00002.pcd.bin") == 2
        with pytest.raises(KeyError):
            reader.index_of("nope.pcd.bin")


def test_unpack_restores_the_directory(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    restored = tmp_path / "restored"
    assert unpack_to_directory(pack_path, restored) == NUM_FRAMES

    original = sorted(lidar_dir.glob("*.pcd.bin"))
    assert [p.name for p in sorted(restored.glob("*.pcd.bin"))] == [p.name for p in original]
    for path in original:
        assert (restored / path.name).read_bytes() == path.read_bytes()


def test_read_pointcloud_returns_devkit_dataclass(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    with PackReader(pack_path) as reader:
        cloud = reader.read_pointcloud(0)
        raw = reader.read_frame(0)

    assert cloud.points.shape == (4, raw.shape[0])
    np.testing.assert_array_equal(cloud.points, raw[:, :4].T)


def test_empty_directory_is_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        pack_directory(empty, tmp_path / "out.pack")


def test_truncated_file_is_detected(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    truncated = tmp_path / "truncated.pack"
    truncated.write_bytes(pack_path.read_bytes()[:-8])

    with pytest.raises(ValueError, match="magic"):
        PackReader(truncated)


def test_foreign_file_is_rejected(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.pack"
    foreign.write_bytes(b"not a pack file" * 8)

    with pytest.raises(ValueError):
        PackReader(foreign)


def test_no_temp_file_survives_a_successful_pack(lidar_dir: Path, tmp_path: Path) -> None:
    pack_path = tmp_path / "out.pack"
    pack_directory(lidar_dir, pack_path)

    assert list(tmp_path.glob("*.tmp")) == []


class TestTransparentResolution:
    """A caller should not have to know whether a scene is packed."""

    def test_loose_file_is_used_when_present(self, lidar_dir: Path) -> None:
        frame_path = lidar_dir / "00000.pcd.bin"
        resolved, name = resolve_frame_path(frame_path)

        assert resolved == frame_path
        assert name is None

    def test_pack_is_used_when_the_loose_file_is_gone(self, lidar_dir: Path) -> None:
        pack_path = pack_path_for(lidar_dir / "00000.pcd.bin")
        pack_directory(lidar_dir, pack_path)

        expected = np.frombuffer(
            (lidar_dir / "00003.pcd.bin").read_bytes(), dtype=np.float32
        ).reshape(-1, 5)
        for path in lidar_dir.glob("*.pcd.bin"):
            path.unlink()
        lidar_dir.rmdir()

        points = load_frame(lidar_dir / "00003.pcd.bin")
        np.testing.assert_array_equal(points, expected)

    def test_both_forms_agree(self, lidar_dir: Path) -> None:
        pack_path = pack_path_for(lidar_dir / "00000.pcd.bin")
        pack_directory(lidar_dir, pack_path)

        from_loose = load_frame(lidar_dir / "00001.pcd.bin")

        reader = PackReader(pack_path)
        from_pack = reader.read_frame(reader.index_of("00001.pcd.bin"))
        reader.close()

        np.testing.assert_array_equal(from_loose, from_pack)

    def test_frame_names_work_in_both_forms(self, lidar_dir: Path) -> None:
        loose_names = frame_names(lidar_dir)

        pack_path = pack_path_for(lidar_dir / "00000.pcd.bin")
        pack_directory(lidar_dir, pack_path)
        for path in lidar_dir.glob("*.pcd.bin"):
            path.unlink()
        lidar_dir.rmdir()

        assert frame_names(lidar_dir) == loose_names

    def test_missing_in_both_forms_fails_loudly(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_frame(tmp_path / "data" / "LIDAR_CONCAT" / "00000.pcd.bin")

    def test_missing_frame_inside_a_pack_fails_loudly(self, lidar_dir: Path) -> None:
        pack_path = pack_path_for(lidar_dir / "00000.pcd.bin")
        pack_directory(lidar_dir, pack_path)
        for path in lidar_dir.glob("*.pcd.bin"):
            path.unlink()
        lidar_dir.rmdir()

        with pytest.raises(KeyError):
            load_frame(lidar_dir / "99999.pcd.bin")


class TestReaderCache:
    """`open_pack` hands readers out, so the cache must not invalidate them."""

    def test_same_path_reuses_one_reader(self, lidar_dir: Path, tmp_path: Path) -> None:
        from t4_devkit.pack import open_pack

        pack_path = tmp_path / "out.pack"
        pack_directory(lidar_dir, pack_path)

        assert open_pack(pack_path) is open_pack(pack_path)

    def test_cache_is_bounded(self, lidar_dir: Path, tmp_path: Path) -> None:
        """Unbounded caching would hold one file descriptor per scene ever touched."""
        from t4_devkit.pack import resolve

        packs = []
        for i in range(resolve.MAX_CACHED_READERS + 3):
            pack_path = tmp_path / f"p{i:03d}.pack"
            pack_directory(lidar_dir, pack_path)
            packs.append(pack_path)
            resolve.open_pack(pack_path)

        assert len(resolve._CACHE) == resolve.MAX_CACHED_READERS

    def test_eviction_does_not_break_a_held_reader(self, lidar_dir: Path, tmp_path: Path) -> None:
        """Closing on eviction would pull the fd out from under a caller mid-read."""
        from t4_devkit.pack import resolve

        first = tmp_path / "first.pack"
        pack_directory(lidar_dir, first)
        held = resolve.open_pack(first)

        for i in range(resolve.MAX_CACHED_READERS + 2):
            other = tmp_path / f"other{i:03d}.pack"
            pack_directory(lidar_dir, other)
            resolve.open_pack(other)

        assert str(first.resolve()) not in resolve._CACHE  # evicted
        assert held.read_frame(0).shape[0] > 0  # still usable


def test_pack_directory_does_not_hold_every_frame_in_memory(
    lidar_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frames must be read inside the worker, not all up front.

    Reading a whole scene up front costs gigabytes of peak RSS for no benefit, so the loader is
    called lazily. This pins that by counting how many reads have happened when the first
    encode starts.
    """
    from t4_devkit.pack import writer

    reads: list[str] = []
    original = Path.read_bytes

    def counting_read(self: Path) -> bytes:
        reads.append(self.name)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read)

    encodes: list[int] = []
    original_encode = writer._encode_and_check

    def counting_encode(*args, **kwargs):
        encodes.append(len(reads))
        return original_encode(*args, **kwargs)

    monkeypatch.setattr(writer, "_encode_and_check", counting_encode)

    writer.pack_directory(lidar_dir, tmp_path / "out.pack", workers=1)

    assert len(reads) == NUM_FRAMES
    # With eager reading every frame is already loaded before the first encode.
    assert encodes[0] < NUM_FRAMES
