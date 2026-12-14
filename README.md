# fork-join-splat

Parallel CPU renderer for 3D Gaussian splatting (NYU PPA, Fall 2026). C++17 + ParlayLib.

## Layout
- `include/splat/` shared types, per-element math kernels, timer (used by seq AND par)
- `src/seq/` sequential baseline (`render_seq`, std::sort, no ParlayLib)
- `src/par/` ParlayLib version (`render_par`)
- `tools/` checker (`check`), later the synthetic generator and grid replication
- `scripts/` bench + plot scripts
- `third_party/parlaylib/` vendored headers (see VERSION)
- `third_party/stb/` vendored `stb_image_write.h`, PNG preview only (see VERSION)
- `SPEC.md` input/output formats, camera conventions, constants
- `data/` scenes (git-ignored), `out/` renders (git-ignored), `results/` CSVs and plots

## Build
CLion: open the folder; pick the `release` CMake profile for timing, `debug` for ASan/UBSan.

Command line (Mac or crunchy):
    cmake --preset release && cmake --build --preset release
    # older CMake without presets:
    cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release && cmake --build build/release -j

Run: `PARLAY_NUM_THREADS=64 ./build/release/render_par --scene data/train --camera 0`
(add `--variant b` for the partition + per-tile sort version of stage 4)

Orbit video: `./build/release/render_orbit --scene data/train` then `scripts/make_video.sh`

Many frames: `render_orbit --batch K` renders K frames at once (nested fork-join, same images);
`--path train` renders the training cameras instead of the orbit; `--no-write`, `--pfm`,
`--variant a|b`, `--dump-cameras FILE` (orbit cameras as a cameras.json for render_seq).
Benchmark on crunchy: `bash scripts/multi_bench.sh` (runs in the background, log in `results/`).

Flags: `-O3 -ffp-contract=off -fno-fast-math` (+ native tuning). Do not add `-ffast-math`:
seq and par must produce the same image.
