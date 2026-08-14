# Lossless LiDAR Compression

A scene's LiDAR frames are stored in one file about **2.6x smaller**, from which every original
`.pcd.bin` is reproduced byte for byte. The byte layout is specified in
[LiDAR Pack Format](../schema/pack.md); this page covers usage and the reasoning behind the
design.

## Reading

```python
from t4_devkit.pack import load_frame

# Uses the loose file when it exists, the scene's pack when it does not.
points = load_frame("<scene>/data/LIDAR_CONCAT/00000.pcd.bin")  # (N, 5) float32
```

Reading through `load_frame` keeps code working whether or not a scene has been packed, so
packing is not a flag day for consumers.

For direct access to a pack:

```python
from t4_devkit.pack import PackReader

with PackReader("<scene>/data/LIDAR_CONCAT.pack") as reader:
    reader.num_frames            # 561
    reader.compression_ratio     # 2.61

    reader.read_frame(0)         # (N, 5) float32, one pread + one decompress
    reader.read_pointcloud(0)    # as a LidarPointCloud
    reader.read_frames(workers=8)  # every frame, in parallel
    reader.verify()              # [] when every stored checksum matches
```

## Writing

```python
from t4_devkit.pack import pack_directory

pack_directory("<scene>/data/LIDAR_CONCAT", "<scene>/data/LIDAR_CONCAT.pack")
# {'n_frames': 561, 'raw_bytes': ..., 'packed_bytes': ..., 'ratio': 2.61, 'version': 1}
```

Every frame is decoded and byte-compared against its source before the file is finalized, so a
mismatch aborts the write rather than producing a bad pack. The same operations are available
from the [`t4pack` CLI](../cli/t4pack.md).

!!! warning "Packing never deletes"

    `pack_directory` only writes. Removing the originals is a separate decision, and should
    follow a successful `verify`.

## Why rearranging bytes is the whole trick

A frame is a list of points, each 5 float32 values — `x`, `y`, `z`, `intensity`, `ring` — stored
**interleaved**: all of point 1, then all of point 2.

Compressors find repetition among neighbouring bytes, and this layout hides it. Consecutive
points are nearly identical, but each `x` sits 20 bytes from the next, and `ring` — the same
small integers repeated thousands of times — is scattered through the file. The repetition is
real; it is just too thinly spread to reach.

Three reversible steps fix that, and ordinary zstd then does the work.

### 1. De-interleave into columns

Write all `x` values, then all `y`, and so on. This alone settles the small fields: once every
`ring` value is adjacent, that column compresses from 1.1 MB to **2.7 KB**.

### 2. Split each float into byte planes

The four bytes of a float32 have very different statistics. Three `x` values from a real frame,
as the bytes actually stored:

| x value | byte 0 | byte 1 | byte 2 | byte 3 |
| --- | --- | --- | --- | --- |
| 13.74696 | `88` | `f3` | `5b` | `41` |
| 13.76426 | `64` | `3a` | `5c` | `41` |
| 13.76616 | `2e` | `42` | `5c` | `41` |

The values are almost equal, yet only the top bytes match: byte 3 holds the sign and magnitude,
byte 0 the finest detail. Every point in a frame is within range of the same sensor, so nearly
all share a magnitude — while the fine detail is sensor noise, which nothing compresses.

Storing all byte-0s together, then all byte-1s, and so on, measured on one real `x` column of
286,828 points where each plane is 280 KB:

| Plane | Compressed | Ratio | Distinct values |
| --- | --- | --- | --- |
| byte 3 — sign + magnitude | **10.2 KB** | **27.4x** | **22** |
| byte 2 — coarse detail | 154.0 KB | 1.8x | 256 |
| byte 1 — fine detail | 280.1 KB | 1.0x | 256 |
| byte 0 — finest detail | 279.5 KB | 1.0x | 256 |

Interleaved, the one compressible byte is buried among three noisy ones and the coder pays close
to the noise price for all four. Separated, only the noise costs full price: **1005 KB → 724 KB
on identical data.**

This transform is equivalent to the `SHUFFLE` filter in blosc and HDF5.

### 3. Narrow integer-valued fields, after proving it is safe

`intensity` and `ring` are stored as floats but hold small whole numbers, so each fits in one
byte. Every value in the frame is checked first; one fractional or out-of-range value and the
field falls back to float32 for that frame, with the choice recorded in the index.

This is the smallest of the three steps — the compressor already exploits how repetitive these
fields are, so narrowing intensity moved it only from 182 KB to 159 KB. Reported ratios come
almost entirely from coordinates, which are about **94% of the compressed payload**.

## Why frames are independent

Each frame is its own zstd stream at level 19 — slow to write, but this data is written once and
read for years.

Compressing *groups* of frames would be smaller, since consecutive frames are very similar, and
is deliberately not done: a random single-frame read would then have to decode a whole group.
Independence is what keeps the read cost below.

## Read cost

Measured on a 455k-point frame, warm cache:

| Stage | Time |
| --- | --- |
| `pread` the compressed chunk | 0.7 ms |
| zstd decompress | 5.4 ms |
| Rebuild the point array | ~4 ms |
| **Total** | **~10 ms** |

A cold cache costs ~52 ms, dominated by storage latency. Whole scenes decode in parallel: one
went from 11.7 s serially to 2.1 s on 8 threads and 1.5 s on 16, with identical output.

End-to-end dataloader throughput scales with reader concurrency rather than decode speed, so this
cost sits behind storage latency. Use `t4pack bench` to measure it on your own hardware.

## Compression ratios

| Subject | Before | After | Ratio |
| --- | --- | --- | --- |
| One 561-frame scene | 4.98 GB | 1.91 GB | **2.61x** |
| 86,273 frames across one day | 0.68 TB | 0.26 TB | **2.57x** |
| A second vehicle's sensor set | — | — | **2.24–2.30x** |

Ratios land between 2.2x and 2.6x depending on sensor and scene, not on tuning. Packing a scene
takes about 31 s across 32 threads.

What remains is the coordinate detail that is indistinguishable from noise — the floor for any
method that must return the original bytes. Quantising coordinates to a half-centimetre grid
measures 3.17x smaller than the current file with a worst-case error of 2.5 mm, but it is lossy
and therefore not part of this format.

## When point cloud fields change

Field layouts change: a timestamp gets added, a channel index widens. That is not a code change
here.

- The codec is chosen **from the data**, not from a field's position. A new field is probed
  `uint8` → `int8` → `uint16` → `int16` → float32.
- The choice is recorded **per frame, per field**, so decoding never assumes a layout and old
  files keep working.
- The version follows the data: a file declares version 2 only if it actually used a 16-bit
  codec, so ordinary frames stay readable by version-1 readers.

The one change needing real work is a record mixing widths — a float64 timestamp beside float32
coordinates. `.pcd.bin` is homogeneous float32 today, and the container assumes it.
