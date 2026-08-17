# Single-frame LiDAR codec benchmark

Compares the `t4pack` codec (branch `feat/lidar-pack`) against HDF5 and Zarr on identical
frames, one frame per store. See `report.html` for the results.

## Ground rules

- **One frame per store.** t4pack compresses each frame as an independent zstd stream, so
  every container here holds exactly one frame. Whole-sequence stores would measure a
  different design.
- **HDF5 and Zarr get columns split and dtypes untouched.** One array per column, every
  column float32 exactly as it arrives. Neither library is told which columns happen to hold
  small integers, so the setup stays plug-and-play for any number and order of columns.
  t4pack's own narrowing is treated as a capability under test.
- **Only lossless codecs**, and every configuration must reproduce the frame byte for byte
  before it is timed.
- **Only documented one-liners.** Combinations needing custom glue were left out rather than
  hand-rolled.

## Running it

```bash
uv run python select_frames.py   # pick the sample -- ONCE; frames.json is committed
uv run python stage.py           # copy frames off NFS onto local disk
uv run python bench.py           # the sweep (~75 min for 81 configs x 88 frames)
uv run python analyze.py         # aggregate into summary.json + console tables
uv run python build_report.py    # render report.html
```

`frames.json` pins the sample: 88 frames across 11 dataset UUIDs (8 j6gen2, 3 jpntaxigen2).
Do not regenerate it, or results stop being comparable across runs.

## Files

| File                   | Role                                                |
| ---------------------- | --------------------------------------------------- |
| `frames.json`          | the pinned sample — dataset UUIDs and frame names   |
| `staged.json`          | local paths + sha256 of each staged frame           |
| `backends.py`          | store backends and the 81-config matrix             |
| `bench.py`             | runner: smoke test, warmup, per-frame measurement   |
| `analyze.py`           | aggregation and Pareto frontiers                    |
| `report_template.html` | report layout; `__DATA__` is replaced at build time |
| `results.jsonl`        | raw per-frame records (7,128 rows)                  |
| `summary.json`         | per-config aggregates                               |
