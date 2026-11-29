# growpatch-rs

**A Rust reimplementation of the seed mode of VC3D GrowPatch: 2x faster on average, with identical quality.**

## Usage

```
cd grower
cargo build --release --locked
./target/release/grower --params params.json --seed X Y Z \
    --target-dir out --segment-name patch --rng-seed 1447
```

The command line is the one of `vc_grow_seg_from_seed` ([ScrollPrize/villa](https://github.com/ScrollPrize/villa), `volume-cartographer`), and the output is tifxyz (`x.tif`, `y.tif`, `z.tif`, `generations.tif`, `meta.json`). Keep the `grower` and `ncp` folders side by side.

To try it on public data, `bench/bench.py` downloads the normal-grid slices of the PHerc. 1447 tutorial seed (about 1.9 GB) and writes `bench/data/params-30.json` (see `bench/README.md`). Then run the command above with `--params ../bench/data/params-30.json --seed 3868 2727 12409`.

For many short patches, run one process per core with `--threads 1`.

## Benchmarks

Wall time of the whole command, median of 5 runs, Mac (Apple M4 Pro), tutorial seed of PHerc. 1447, one thread. "GrowPatch + #2602" is GrowPatch with the open PR #2602 and a query-cache change.

| Case | GrowPatch | GrowPatch + #2602 | growpatch-rs | Speed-up |
|---|---:|---:|---:|---:|
| 30 generations | 12.97 s | 9.24 s | 5.79 s | 2.2x (1.6x) |
| 70 generations | 38.08 s | 27.70 s | 16.69 s | 2.3x (1.7x) |

On a batch of 24 ring patches of PHerc. 0800 (10 processes at once): GrowPatch 9.59 s, GrowPatch + #2602 6.79 s, growpatch-rs 3.72 s.

## Options

| Option | Meaning |
|---|---|
| `--params FILE` | JSON parameter file (keys below). |
| `--seed X Y Z` | Seed point in voxels. |
| `--target-dir DIR` | Output folder. |
| `--segment-name NAME` | Name in `meta.json` (default `segment`). |
| `--rng-seed N` | Seed of the random offsets (default 0). |
| `--order rounds` | Default. The output is the same at every thread count. |
| `--order sequential` | The candidate order and random sequence of one-thread GrowPatch, for a direct comparison. |
| `--threads N` | Number of threads (default: all cores). |
| `--kernel fast` / `exact` | Normal-grid kernel. `exact` gives the same values as the C++ code compiled without fused multiply-add. |

`--volume` is accepted and ignored.

| Parameter key | Default |
|---|---|
| `mode` | `seed` (the only mode) |
| `normal_grid_path` | needed |
| `generations` | 100 |
| `step_size` | the `spiral-step` of the grid metadata |
| `dist_weight`, `straight_weight`, `sdir_weight`, `normal_weight`, `snap_weight` | 1.0, 0.2, 1.0, 10, 0.1 |
| `z_min`, `z_max`, `y_min`, `y_max`, `x_min`, `x_max` | no limit |
| `voxelsize` | 1.0 (for the area in `meta.json`) |

Other keys are ignored. The normal grid is a GridStore folder (version 3) with `metadata.json` and `xy/`, `xz/`, `yz/` slices, as made by the VC3D normal-grid tools.

An optional profile-guided build, `grower/scripts/build-pgo.sh <normal grid folder>`, is 7 to 8 % faster at one thread with the same output.

## Validation

The full record is in `docs/GATES.md`. Each test rule was fixed before its first run, on public data.

| Test | Result |
|---|---|
| Solve by solve, against GrowPatch (PHerc. 1447 and PHerc. 0800, 6 seeds) | Pass on Mac and Linux: one-point solves within 1e-6 voxel, at least 192 of 193 local solves per seed within 0.05 voxel and 1 % cost. |
| Full patches (PHerc. 1447, 6 held-out seeds) | Pass: share near the published winding, area and distance to the GrowPatch patch all inside the spread of GrowPatch against itself. |
| Ring growth (PHerc. 0800, 3 areas) | Pass: clean one-sheet area 2.24 to 3.46 cm², against 1.31 to 2.80 cm² for GrowPatch. |

## Limits

- Seed mode only: no volume losses, no resume or expansion mode, no inpaint, no corrections.
- Not byte-identical to GrowPatch, and outputs differ between macOS and Linux. GrowPatch itself is not stable at that level: a 1e-7 voxel change can move its result far.
- Tested on PHerc. 1447 and PHerc. 0800 with the public m7 normal grids, `step_size` 20, up to 70 generations.

## Licence

GPL-3.0-or-later (see `LICENSE`). The grower ports code from Volume Cartographer. `NOTICE` names the sources and lists the dependencies.
