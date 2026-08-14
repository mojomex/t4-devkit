# LiDAR Pack Format

A lossless container that replaces a scene's directory of raw LiDAR frames with a single file:

```
<scene>/data/LIDAR_CONCAT/00000.pcd.bin   ->   <scene>/data/LIDAR_CONCAT.pack
<scene>/data/LIDAR_CONCAT/00001.pcd.bin
...
```

This page is the specification. For usage and design rationale, see
[Lossless LiDAR Compression](../tutorials/pack.md).

## Byte layout

All integers are little-endian.

| Offset | Size | Contents |
| --- | --- | --- |
| `0` | 8 | Magic `T4PACK\x00\x01` |
| `8` | — | Frame blobs, back to back. Each is an independent zstd stream. |
| `index_offset` | `index_size` | Index: a zstd-compressed JSON object |
| `EOF - 24` | 8 | `uint64 index_offset` |
| `EOF - 16` | 8 | `uint64 index_size` |
| `EOF - 8` | 8 | Magic repeated |

The index is at the end because a frame's offset is only known once written, and the trailer
points back to it, so opening a file is two small reads rather than a scan. The magic at both
ends makes a truncated file fail on open instead of at whichever frame is missing.

## Index

```json
{
  "format": "t4pack",
  "version": 1,
  "n_frames": 561,
  "zstd_level": 19,
  "num_pts_feats": 5,
  "fields": ["x", "y", "z", "intensity", "ring"],
  "frames": [
    {
      "name": "00000.pcd.bin",
      "offset": 8,
      "size": 2198431,
      "n_points": 286828,
      "crc32": 2915334963,
      "raw_size": 5736560,
      "dtypes": ["f4s", "f4s", "f4s", "u1", "i1"]
    }
  ]
}
```

| Key | Meaning |
| --- | --- |
| `format` | Always `"t4pack"`. |
| `version` | `1` or `2` — see [versioning](#versioning). |
| `n_frames` | Number of frame records. |
| `zstd_level` | Level used when writing. Informational; decoding does not need it. |
| `num_pts_feats` | float32 fields per point. Absent in the earliest files, where it is 5. |
| `fields` | Field names. Added in version 2; absent means the canonical T4 layout. |
| `frames[].name` | Original file name — the identity a frame is looked up by. |
| `frames[].offset`, `.size` | Where the blob is, so a frame can be read on its own. |
| `frames[].n_points` | Point count, needed to size the decode buffers. |
| `frames[].crc32` | CRC32 of the **original file bytes**. |
| `frames[].raw_size` | Original file size, which ratios are measured against. |
| `frames[].dtypes` | Codec used for each field, in field order. |

Frames are stored in sorted file-name order, so packing the same directory twice is
deterministic.

## Frame blob

Before compression, a frame is its fields concatenated in field order, each encoded
independently. There is no per-field header: the index already says how to read each one.

| Codec | Stored as | Chosen when |
| --- | --- | --- |
| `f4s` | float32, as four byte planes | Coordinates always; any field that fits nothing below |
| `u1` | `uint8`, 1 byte/point | Every value is an integer in `[0, 255]` |
| `i1` | `int8`, 1 byte/point | Every value is an integer in `[-128, 127]` |
| `u2` | `uint16`, 2 bytes/point | Every value is an integer in `[0, 65535]` |
| `i2` | `int16`, 2 bytes/point | Every value is an integer in `[-32768, 32767]` |

`f4s` regroups a float32 column by byte position — all byte-0s first, then all byte-1s, and so
on — equivalent to the `SHUFFLE` filter in blosc and HDF5.

The narrowing codecs are applied only after checking **every value in the frame**. One fractional
or out-of-range value disqualifies that field for that frame and it falls back to `f4s`. Because
the choice is recorded per frame and per field, unusual data costs file size, never accuracy.

## Versioning

The declared version is derived from the codecs a file actually uses, not from the writer:

- **Version 1** — only `f4s`, `u1`, `i1`. Canonical T4 data always lands here, so files written
  today stay readable by existing readers and packs already written need no migration.
- **Version 2** — a 16-bit codec was needed somewhere, or field names are recorded.

A reader that does not know version 2 rejects the file explicitly rather than misreading it.

## Guarantees

- **Byte-exact round trip.** Every frame is decoded and compared against its source before the
  file is finalized; a mismatch aborts the write.
- **Auditable without the originals.** The stored CRC32 is of the original bytes.
- **Atomic writes.** Built under a `.tmp` name and renamed only when complete.
- **Random access.** One `pread` plus one decompress per frame; no other frame is touched.
- **Concurrency.** Reads are positional and share no file offset, so one open reader serves many
  threads or dataloader workers.

## Limitations

- The container assumes a **homogeneous float32 record**, which is what `.pcd.bin` is. Mixing
  widths — a float64 timestamp beside float32 coordinates — would need a format extension, not
  just a new codec.
- Frames are compressed independently, so the file is larger than one sharing a dictionary across
  frames. This buys single-frame random access; see
  [why frames are independent](../tutorials/pack.md#why-frames-are-independent).
- Point order is preserved, because the guarantee is byte-level rather than set-level.
