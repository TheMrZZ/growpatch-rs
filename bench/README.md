# Benchmark

`bench.py` times growpatch-rs on the tutorial seed of PHerc. 1447 (3868 2727 12409) with the public m7 normal grid of the Vesuvius Challenge. It needs Python 3.8 or later and no other package.

```
cd grower && cargo build --release && cd ../bench
python3 bench.py --grower ../grower/target/release/grower --data ./data \
    --generations 30 --threads 1,10 --runs 5
```

Parameters of the run: `{"mode": "seed", "generations": 30, "step_size": 20, "voxelsize": 8.64, "z_min": 11520, "z_max": 13440, "normal_grid_path": <folder>}`, `--rng-seed 1447`, round order, kernel `fast`.

## What the script does

1. **Download.** It downloads the slice files that the run needs.
   - For 30 generations, it downloads the 2,697 files of `tutorial-g30-slices.txt` and `metadata.json`, about 1.9 GB. A recorded run of the grower made this list.
   - For other generation counts, it downloads all `xy` slices from z 11520 to 13440, and the `xz` and `yz` slices within (generations × 20 + 400) voxels of the seed.
2. **Completeness check.** It makes one run without timing. The grower writes the slices that it asked for. Every asked slice that the bucket has but the local copy has not is downloaded, and the run is made again. A missing slice file changes the output, so the script does not time a run until no slice is missing.
3. **Timed runs.** It makes one warm run of each case, then the counted runs, alternated. It prints the median, lowest and highest wall time, and the joined sha256 of `x.tif`, `y.tif` and `z.tif` of each case.

## Expected result (30 generations)

- 3,360 vertices added, area 0.972103 cm².
- sha256 of `x.tif`, `y.tif` and `z.tif` joined in that order, at any thread count:
  - macOS arm64: begins with `e12e3a6ccd09a300`;
  - Linux x86-64: begins with `18ab7201513ddd72`.
- A third machine can give a third digest.
- Times for scale (single runs, not a benchmark result):
  - Apple M4 Pro: about 4.6 s at 1 thread, 1.5 s at 10 threads;
  - AMD Ryzen 5 5600X: about 6.9 s at 1 thread, 2.5 s at 6 threads.

## Comparison with VC3D GrowPatch

`--gp PATH --gp-volume VOLUME` also times `vc_grow_seg_from_seed` of VC3D, with the runs alternated. It runs on one thread, with no grid-cache eviction.

GrowPatch opens the volume only to read one voxel for a log line. A local copy of the public m7 prediction of the same scan is enough (a remote URL works only if your VC3D build reads remote zarr):
`https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr`

## Notes

- Wall times depend on the machine and its load. Close other heavy programs.
- The first run of each case reads the grid files from disk. The counted runs read them from the file cache.
- The data are public data of the Vesuvius Challenge, with their own terms of use.
