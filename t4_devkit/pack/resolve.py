from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .reader import PackReader
from .writer import FRAME_SUFFIX

if TYPE_CHECKING:
    from t4_devkit.typing import NDArrayFloat, PathLike

__all__ = [
    "MAX_CACHED_READERS",
    "PACK_SUFFIX",
    "clear_pack_cache",
    "load_frame",
    "open_pack",
    "pack_path_for",
    "resolve_frame_path",
]

PACK_SUFFIX = ".pack"
"""Suffix of a pack file. ``data/LIDAR_CONCAT/`` is replaced by ``data/LIDAR_CONCAT.pack``."""

MAX_CACHED_READERS = 64
"""Cap on cached readers. Each holds a file descriptor, so this must not grow without bound."""

_CACHE: OrderedDict[str, PackReader] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def open_pack(pack_path: PathLike) -> PackReader:
    """Open a pack file, reusing an already-open reader when there is one.

    Opening parses the index, which is wasted work when a scene is read again. Sharing is safe
    because reads are positional and share no file offset. The cache keeps at most
    :data:`MAX_CACHED_READERS` readers, evicting the least recently used, because each one holds
    a file descriptor.

    Args:
        pack_path (PathLike): Path to the pack file.

    Returns:
        PackReader: A reader for that file. Do not close it; it belongs to the cache.
    """
    key = str(Path(pack_path).resolve())
    with _CACHE_LOCK:
        reader = _CACHE.get(key)
        if reader is not None:
            _CACHE.move_to_end(key)
            return reader

        reader = PackReader(key)
        _CACHE[key] = reader
        while len(_CACHE) > MAX_CACHED_READERS:
            # Evict without closing: open_pack hands readers out, so closing here would pull
            # the file descriptor out from under a caller that is still reading. The reader
            # closes itself once the last reference to it goes away.
            _CACHE.popitem(last=False)
        return reader


def clear_pack_cache() -> None:
    """Close and drop every cached reader.

    Call this after a fork, or when a pack has been rewritten in place.
    """
    with _CACHE_LOCK:
        for reader in _CACHE.values():
            reader.close()
        _CACHE.clear()


def pack_path_for(frame_path: PathLike) -> Path:
    """Pack file that would hold a given raw frame.

    Args:
        frame_path (PathLike): Path to a raw frame, such as
            ``<scene>/data/LIDAR_CONCAT/00042.pcd.bin``.

    Returns:
        Path: The corresponding pack, ``<scene>/data/LIDAR_CONCAT.pack``.
    """
    frame_path = Path(frame_path)
    return frame_path.parent.with_suffix(PACK_SUFFIX)


def resolve_frame_path(frame_path: PathLike) -> tuple[Path, str | None]:
    """Work out where a frame's data actually lives.

    A scene holds either loose frame files or the pack that replaced them; this is the single
    place that decides which.

    Args:
        frame_path (PathLike): Path to a raw frame, whether or not it still exists.

    Returns:
        tuple[Path, str | None]: The file to read, and the frame name to look up inside it when
            that file is a pack (None when the loose file is used directly).

    Raises:
        FileNotFoundError: If neither the loose file nor a pack containing it exists.
    """
    frame_path = Path(frame_path)
    if frame_path.exists():
        return frame_path, None

    pack_path = pack_path_for(frame_path)
    if pack_path.exists():
        return pack_path, frame_path.name

    raise FileNotFoundError(
        f"{frame_path} does not exist and neither does {pack_path} -- "
        f"the frame is available in neither loose nor packed form"
    )


def load_frame(frame_path: PathLike, num_pts_feats: int | None = None) -> NDArrayFloat:
    """Load one LiDAR frame, from a loose file or from a pack, transparently.

    Reading through this keeps code working whether or not a scene has been packed.

    Args:
        frame_path (PathLike): Path to the raw frame, whether or not it still exists.
        num_pts_feats (int | None): Number of float32 fields per point. Only consulted for
            loose files, where the layout cannot be discovered from the data; a pack records
            its own layout. Defaults to the pack's value, or 5.

    Returns:
        NDArrayFloat: Points in the shape ``(N, F)``, float32.

    Raises:
        FileNotFoundError: If the frame exists in neither form.
        KeyError: If a pack exists but does not contain this frame.
    """
    path, name = resolve_frame_path(frame_path)

    if name is None:
        feats = 5 if num_pts_feats is None else num_pts_feats
        return np.fromfile(path, dtype=np.float32).reshape(-1, feats)

    reader = open_pack(path)
    return reader.read_frame(reader.index_of(name))


def frame_names(lidar_dir: PathLike) -> list[str]:
    """Names of every frame of a sensor, whether the scene is packed or not.

    Args:
        lidar_dir (PathLike): Sensor directory, e.g. ``<scene>/data/LIDAR_CONCAT``.

    Returns:
        list[str]: Frame file names in order. Empty if the sensor has neither form.
    """
    lidar_dir = Path(lidar_dir)
    if lidar_dir.is_dir():
        return sorted(path.name for path in lidar_dir.glob(f"*{FRAME_SUFFIX}"))

    pack_path = lidar_dir.with_suffix(PACK_SUFFIX)
    if pack_path.exists():
        return open_pack(pack_path).frame_names()

    return []
