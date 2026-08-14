`t4pack` losslessly packs a scene's LiDAR frames into a single file, verifies it, and expands it
again. See the [format specification](../schema/pack.md) and
[guide](../tutorials/pack.md).

```shell
$ t4pack -h

 Usage: t4pack [OPTIONS] COMMAND [ARGS]...

 Losslessly pack, verify and unpack T4 LiDAR frames.

╭─ Commands ────────────────────────────────────────────────────────────────────────────────────╮
│ pack     Pack a directory of frames. Every frame is byte-verified before the file is kept.     │
│ verify   Check a pack, either against the original files or against its own checksums.         │
│ unpack   Reconstruct the original frame files, checksum-verified per frame.                    │
│ info     Report a pack's layout, size and compression ratio without decoding anything.         │
│ bench    Measure read cost, which is what decides whether this is usable in a dataloader.      │
╰───────────────────────────────────────────────────────────────────────────────────────────────╯
```

## `pack`

Compresses every `*.pcd.bin` in a directory into one file. Each frame is decoded again and
compared byte for byte with its source before the file is finalized.

```shell
$ t4pack pack <scene>/data/LIDAR_CONCAT <scene>/data/LIDAR_CONCAT.pack
{
  "n_frames": 561,
  "raw_bytes": 5346041856,
  "packed_bytes": 2048253952,
  "ratio": 2.61,
  "version": 1,
  "elapsed_sec": 31.02
}
```

| Option | Default | Meaning |
| --- | --- | --- |
| `-l`, `--level` | `19` | zstd level. |
| `-j`, `--workers` | `16` | Compression threads. |
| `-f`, `--num-pts-feats` | `5` | float32 fields per point. |

!!! warning "Packing never deletes"

    `pack` only writes. Removing the originals is a separate decision, and should follow a
    successful `verify`.

## `verify`

With `--src-dir`, compares against the original files. Without it, checks every frame against the
CRC32 stored when it was packed, which needs no access to the originals. Exits non-zero if any
frame fails.

```shell
$ t4pack verify <scene>/data/LIDAR_CONCAT.pack --src-dir <scene>/data/LIDAR_CONCAT
verified 561 frames against <scene>/data/LIDAR_CONCAT: 561 identical, 0 mismatched

$ t4pack verify <scene>/data/LIDAR_CONCAT.pack
verified 561 frames against stored checksums: 561 identical, 0 mismatched
```

## `unpack`

Reconstructs the original files, re-checking each checksum as it writes.

```shell
$ t4pack unpack <scene>/data/LIDAR_CONCAT.pack /tmp/restored
unpacked 561 frames to /tmp/restored
```

## `info`

Reads only the index; no frame is decoded.

```shell
$ t4pack info <scene>/data/LIDAR_CONCAT.pack
{
  "version": 1,
  "n_frames": 561,
  "fields": ["x", "y", "z", "intensity", "ring"],
  "num_pts_feats": 5,
  "zstd_level": 19,
  "n_points_total": 160910508,
  "raw_bytes": 5346041856,
  "packed_bytes": 2048253952,
  "ratio": 2.61
}
```

## `bench`

Times frame reads — the number that decides whether the format is usable in a training
dataloader.

```shell
$ t4pack bench <scene>/data/LIDAR_CONCAT.pack -n 200 -j 8
```

The first run is cold-cache; repeat it for the warm number. Raising `-j` mostly measures storage
concurrency rather than decode speed, which is what end-to-end throughput scales with anyway.
