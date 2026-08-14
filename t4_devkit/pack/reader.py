from __future__ import annotations

import contextlib
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import zstandard as zstd

from .codec import (
    FORMAT_NAME,
    FORMAT_VERSION,
    LEGACY_FORMAT_VERSION,
    MAGIC,
    decode_frame,
    frame_crc32,
)

if TYPE_CHECKING:
    from typing_extensions import Self

    from t4_devkit.dataclass import LidarPointCloud
    from t4_devkit.typing import NDArrayFloat, PathLike

__all__ = ["TRAILER_SIZE", "PackReader"]

TRAILER_SIZE = 16 + len(MAGIC)
"""Bytes at the end of the file: index offset, index size, and the magic repeated."""

_SUPPORTED_VERSIONS = (LEGACY_FORMAT_VERSION, FORMAT_VERSION)


class PackReader:
    """Random-access reader for a ``.pack`` file of LiDAR frames.

    Reading one frame is one ``pread`` plus one decompress; no other frame is touched. Reads
    are positional and share no file offset, so one open reader serves many threads.

    Examples:
        >>> with PackReader("LIDAR_CONCAT.pack") as reader:
        ...     points = reader.read_frame(0)  # (N, 5) float32
        ...     print(reader.num_frames, points.shape)

    Attributes:
        path (Path): Path of the pack file.
        index (dict): The file's index, as stored.
        frames (list[dict]): Per-frame records, in file order.
        num_frames (int): Number of frames.
        field_names (list[str] | None): Field names, when the writer recorded them.
    """

    def __init__(self, filepath: PathLike) -> None:
        """Open a pack file.

        Args:
            filepath (PathLike): Path to the ``.pack`` file.

        Raises:
            ValueError: If the magic bytes are missing at either end (how a truncated or
                unrelated file is caught up front), or the format version is unsupported.
        """
        self.path = Path(filepath)
        self._fd: int | None = os.open(self.path, os.O_RDONLY)

        size = os.path.getsize(filepath)
        if size < TRAILER_SIZE + len(MAGIC):
            raise ValueError(f"{filepath}: too small to be a {FORMAT_NAME} file")

        trailer = os.pread(self._fd, TRAILER_SIZE, size - TRAILER_SIZE)
        index_offset, index_size = struct.unpack("<QQ", trailer[:16])
        if trailer[16:] != MAGIC:
            raise ValueError(f"{filepath}: bad trailer magic (truncated file?)")
        if os.pread(self._fd, len(MAGIC), 0) != MAGIC:
            raise ValueError(f"{filepath}: bad header magic (not a {FORMAT_NAME} file)")

        index = json.loads(
            zstd.ZstdDecompressor().decompress(os.pread(self._fd, index_size, index_offset))
        )
        if index.get("format") != FORMAT_NAME:
            raise ValueError(f"{filepath}: unexpected format {index.get('format')!r}")
        if index.get("version") not in _SUPPORTED_VERSIONS:
            raise ValueError(
                f"{filepath}: unsupported version {index.get('version')!r}, "
                f"this reader supports {_SUPPORTED_VERSIONS}"
            )

        self.index = index
        self.frames: list[dict] = index["frames"]
        self.num_frames: int = index["n_frames"]
        # Recorded since format version 2; legacy packs are always the canonical T4 layout.
        self.field_names: list[str] | None = index.get("fields")
        self._by_name: dict[str, int] | None = None

    def __len__(self) -> int:
        return self.num_frames

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __del__(self) -> None:
        # A finalizer must never raise; interpreter shutdown can already have torn down
        # anything close() touches.
        with contextlib.suppress(Exception):
            self.close()

    def close(self) -> None:
        """Close the underlying file descriptor. Idempotent."""
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _require_fd(self) -> int:
        if self._fd is None:
            raise ValueError(f"{self.path}: reader is closed")
        return self._fd

    def frame_names(self) -> list[str]:
        """Original file name of every frame, in file order.

        Returns:
            list[str]: File names such as ``00000.pcd.bin``.
        """
        return [frame["name"] for frame in self.frames]

    def index_of(self, name: str) -> int:
        """Look up a frame by its original file name.

        Args:
            name (str): Original file name.

        Returns:
            int: Frame index.

        Raises:
            KeyError: If no frame has that name.
        """
        if self._by_name is None:
            self._by_name = {frame["name"]: i for i, frame in enumerate(self.frames)}
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"{self.path}: no frame named {name!r}") from None

    def read_frame(self, index: int) -> NDArrayFloat:
        """Read and decompress one frame.

        Args:
            index (int): Frame index.

        Returns:
            NDArrayFloat: Points in the shape ``(N, F)``, float32.
        """
        frame = self.frames[index]
        blob = os.pread(self._require_fd(), frame["size"], frame["offset"])
        return decode_frame(blob, frame["dtypes"], frame["n_points"])

    def read_frames(self, indices: list[int] | None = None, workers: int = 8) -> list[NDArrayFloat]:
        """Read many frames in parallel.

        Bulk reads are dominated by storage latency rather than decode cost, so issuing them
        concurrently is what makes this fast. The result is identical either way.

        Args:
            indices (list[int] | None): Frames to read. Defaults to all of them, in order.
            workers (int): Number of threads. Decompression releases the GIL, so threads are
                effective here.

        Returns:
            list[NDArrayFloat]: Decoded frames, in the order requested.
        """
        wanted = list(range(self.num_frames)) if indices is None else indices
        if workers <= 1 or len(wanted) <= 1:
            return [self.read_frame(i) for i in wanted]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(self.read_frame, wanted))

    def frame_bytes(self, index: int) -> bytes:
        """Reconstruct the original file contents of one frame.

        Args:
            index (int): Frame index.

        Returns:
            bytes: Bytes identical to the original ``.pcd.bin`` file.
        """
        return self.read_frame(index).tobytes()

    def verify_frame(self, index: int) -> bool:
        """Check one frame against the checksum stored when it was packed.

        Needs no access to the original files.

        Args:
            index (int): Frame index.

        Returns:
            bool: True if the reconstructed bytes match the stored CRC32.
        """
        return frame_crc32(self.frame_bytes(index)) == self.frames[index]["crc32"]

    def verify(self, workers: int = 8) -> list[str]:
        """Check every frame against its stored checksum.

        Args:
            workers (int): Number of threads.

        Returns:
            list[str]: Names of frames that failed. Empty means the file is intact.
        """
        indices = list(range(self.num_frames))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            results = list(executor.map(self.verify_frame, indices))
        return [self.frames[i]["name"] for i, ok in enumerate(results) if not ok]

    def read_pointcloud(self, index: int) -> LidarPointCloud:
        """Read one frame as a :class:`~t4_devkit.dataclass.LidarPointCloud`.

        Args:
            index (int): Frame index.

        Returns:
            LidarPointCloud: Point cloud holding the leading ``x, y, z, intensity`` fields,
                in the ``(4, N)`` layout the dataclass uses.
        """
        from t4_devkit.dataclass import LidarPointCloud

        points = self.read_frame(index)
        return LidarPointCloud(points[:, : LidarPointCloud.num_dims()].T)

    @property
    def raw_bytes(self) -> int:
        """Total size of the original files this pack replaces.

        Returns:
            int: Sum of the recorded original sizes.
        """
        return sum(frame["raw_size"] for frame in self.frames)

    @property
    def packed_bytes(self) -> int:
        """Size of the pack file itself.

        Returns:
            int: File size in bytes.
        """
        return os.path.getsize(self.path)

    @property
    def compression_ratio(self) -> float:
        """How much smaller the pack is than the files it replaces.

        Returns:
            float: Original bytes divided by packed bytes.
        """
        return self.raw_bytes / self.packed_bytes
