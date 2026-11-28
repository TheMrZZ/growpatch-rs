#!/bin/sh
# Optional profile-guided build of the grower. Same output as the plain build (checked on macOS arm64 and Linux x86-64);
# 3 to 9 % faster in our tests. It needs the llvm-tools component of your Rust toolchain and a normal grid to train on.
#
# usage: scripts/build-pgo.sh <normal grid folder> [seed x y z]
#   The default seed (3868 2727 12409) is the tutorial seed of PHerc. 1447; use a seed inside your grid.
# Result: target-pgo/release/grower
set -eu
GRID=${1:?usage: scripts/build-pgo.sh <normal grid folder> [x y z]}; X=${2:-3868}; Y=${3:-2727}; Z=${4:-12409}
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"
rustup component add llvm-tools >/dev/null 2>&1 || true
PROFDATA=$(ls "$(rustc --print sysroot)"/lib/rustlib/*/bin/llvm-profdata 2>/dev/null | head -1)
[ -x "$PROFDATA" ] || { echo "llvm-profdata not found: run 'rustup component add llvm-tools'" >&2; exit 1; }
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
printf '{"mode":"seed","generations":30,"step_size":20,"voxelsize":8.64,"normal_grid_path":"%s"}\n' "$GRID" > "$WORK/p.json"
# 1. instrumented build
CARGO_TARGET_DIR=target-pgo-gen RUSTFLAGS="-Cprofile-generate=$WORK/prof" cargo build --release --locked
# 2. training: the two orders, one thread and several threads
G=target-pgo-gen/release/grower
$G --params "$WORK/p.json" --seed "$X" "$Y" "$Z" --target-dir "$WORK/a" --segment-name r --rng-seed 1447 >/dev/null
$G --params "$WORK/p.json" --seed "$X" "$Y" "$Z" --target-dir "$WORK/b" --segment-name r --rng-seed 1447 --threads 1 >/dev/null
$G --params "$WORK/p.json" --seed "$X" "$Y" "$Z" --target-dir "$WORK/c" --segment-name r --rng-seed 1447 --order sequential --kernel exact >/dev/null
# 3. merge the profiles and build with them
"$PROFDATA" merge -o "$WORK/merged.profdata" "$WORK"/prof/*.profraw
CARGO_TARGET_DIR=target-pgo RUSTFLAGS="-Cprofile-use=$WORK/merged.profdata" cargo build --release --locked
echo "built target-pgo/release/grower"
