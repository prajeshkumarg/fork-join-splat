# SPEC

What `render_seq` and `render_par` take in, what they write out, and which constants they use.
Both binaries must follow this exactly, so that their outputs can be compared.

## Scene input

- File: `<scene>/point_cloud/iteration_<N>/point_cloud.ply` (`--iter`, default 30000), or `--ply FILE`.
- Format: binary little-endian PLY, one `vertex` element, all properties `float`. Properties are
  looked up by name.
- Activations are applied at load time:
  - scales: `exp(scale_k)`
  - opacity: `sigmoid(opacity)`
  - rotation: `rot_0..3` = (w, x, y, z), normalized with eps 1e-12
- SH: `f_dc_0..2` plus `f_rest_*`. The file stores `f_rest` channel-major. In memory the layout is
  `[i][k][rgb]` (k = 0 is DC), the same as `forward.cu`. The degree comes from the `f_rest` count.

## Camera

- File: `<scene>/cameras.json` (from 3DGS training), or `--cameras FILE`. `--camera K` selects
  the K-th entry, 0-based. In 3DGS files this equals the entry's `id`.
- `rotation` is the **camera-to-world** rotation, given as rows. `position` is the camera center
  in world space. The renderer uses world-to-camera:
  `R_w2c = rotationᵀ`, `t_w2c = −R_w2c · position`. These are computed in double and stored as float.
- Axes follow COLMAP/OpenCV: x right, y down, z forward (into the scene).
- **Resolution:** the default is the native `width × height` from the file (Train cam 0 is
  1959×1090).
  - `--width W` and `--height H` set the output size.
  - If only one is given, the other is `round(native aspect × given)`.
  - `fx` is scaled by W/W₀ and `fy` by H/H₀, so the field of view is kept in each axis.
- **Principal point:** always the image center, as in diff-gaussian-rasterization. In its pixel
  coordinates (pixel (i, j) has its center at the integers (i, j); `ndc2Pix` in `forward.cu`), a
  camera-space point (x, y, z) lands at
  `px = fx·x/z + (W−1)/2`, `py = fy·y/z + (H−1)/2`.
  This is the same point as (W/2, H/2) when pixel *edges* are at the integers. A half-pixel slip
  here costs PSNR against the gsplat ground truth.

## Background

`--bg R,G,B` takes floats in [0, 1]. The default is `0,0,0` (black), matching
`white_background=False` in the scene's `cfg_args`. Each pixel gets `C + T_final · bg`.

## Output

`--out BASE` writes `BASE.pfm` and `BASE.png`. The default is `out/<binary>_cam<K>`.

### In memory
`Image` is float32 RGB, interleaved, **row 0 = top** (y grows downward, as in the camera).

### PFM: the exact output, the only thing the checker compares
- Header `PF\n<W> <H>\n-1.0\n`, followed by float32 **little-endian** data (the negative scale
  marks little-endian).
- Rows are stored **bottom-to-top**, as the PFM standard says. `write_pfm` flips on write and
  `read_pfm` flips back, so code using these functions always sees row 0 = top. Any other reader
  must flip too, for example:
  ```python
  def read_pfm(path):
      with open(path, 'rb') as f:
          assert f.readline().strip() == b'PF'
          w, h = map(int, f.readline().split())
          scale = float(f.readline())
          img = np.fromfile(f, '<f4' if scale < 0 else '>f4').reshape(h, w, 3)
      return np.flipud(img)          # -> row 0 = top
  ```
- **gsplat ground-truth images** are row 0 = top. Give them to the checker as `.npy` directly
  (see Checker below), not converted to PFM. That skips the step where a flip or transpose bug
  can slip in. If one must become a PFM anyway, write it top-to-bottom through `write_pfm` (or
  `np.flipud` it before writing raw PFM rows), otherwise the comparison is upside down.

### PNG: preview only, never compared
8-bit RGB, row 0 = top. Each value is clamped to [0, 1] (NaN → 0), multiplied by 255 and
rounded. No gamma correction. Written with `stb_image_write` (vendored in `third_party/stb/`).

## Ported renderer: diff-gaussian-rasterization

The per-element math is a port of **diff-gaussian-rasterization @ `9c5c2028`**, the commit that
`graphdeco-inria/gaussian-splatting` pins as its submodule. The parts ported are
`cuda_rasterizer/forward.cu` (`preprocessCUDA`, `computeCov3D`, `computeCov2D`,
`computeColorFromSH`, `renderCUDA`) and `auxiliary.h` (`in_frustum`, `getRect`, `ndc2Pix`, the SH
constants), with `antialiasing = false`. The port in `include/splat/kernels.hpp` follows the CUDA
code statement by statement, including glm's column-major matrix layout. It was checked against
an independent float64 implementation on 25 pixels of Train camera 0: max abs difference 9.3e-6.

## Projection and culling (stages 1–2)

A Gaussian is dropped when any of these holds, in this order:
1. view-space z ≤ **0.2** (`in_frustum`; this is separate from `znear = 0.01` in the projection
   matrix, which only affects the unused NDC z)
2. after adding the low-pass 0.3, the 2D covariance has det == 0
3. its tile rectangle (`getRect`, below) covers no tiles

Details that matter for matching diff-gaussian-rasterization:
- 2D covariance: diff-gaussian-rasterization clamps x/z and y/z to ±1.3·tan_fov before building the Jacobian.
- Screen radius: `ceil(3·sqrt(λ_max))`, where `λ = mid ± sqrt(max(0.1, mid² − det))`.
- Tile rectangle: `x0 = clamp(trunc((px − r)/16))`, `x1 = clamp(trunc((px + r + 15)/16))`,
  likewise for y, each clamped to [0, tiles]. Float→int conversions saturate as on CUDA.
- `ndc2Pix` is computed in double, because of its `1.0` literals.
- Color: SH evaluated at `normalize(mean − camera center)`, then + 0.5, then clamped at 0.

## Blending (stage 5)

These are in `include/splat/kernels.hpp` and shared by both renderers.

| Constant | Value | Meaning |
|---|---|---|
| `ALPHA_MAX` | 0.99 | α = min(0.99, opacity · exp(power)), power = −½(a·dx² + c·dy²) − b·dx·dy |
| `ALPHA_MIN` | 1/255 | skip the Gaussian at this pixel if α < 1/255 (also skipped if power > 0) |
| `T_MIN` | 1e-4 | if T·(1−α) < 1e-4, stop **without** blending this Gaussian (exclusive) |
| `LOWPASS` | 0.3 | added to the diagonal of the 2D covariance |
| `TILE` | 16 | tile size in pixels |

Per pixel: `C += color·α·T`, then `T = T·(1−α)`. Final value `C + T·bg`. Pixel (x, y) is
sampled at its integer coordinates (diff-gaussian-rasterization's pixel-center convention, see Camera).

## Deviation from the reference: skipping hopeless exps

`blend_pixel` skips a Gaussian when `power < -6` (`EXP_SKIP`), before calling `std::exp`. This is
not in diff-gaussian-rasterization, but it cannot change the image: opacity <= 1, so
alpha = opacity * exp(power) <= exp(-6) ~= 0.0025, which is below `ALPHA_MIN` = 1/255 ~= 0.0039,
and the reference skips that Gaussian anyway. It is in the shared kernel, so seq and par both get it.

Why: most (pixel, Gaussian) pairs in a tile are far from the Gaussian's center, so `power` is very
negative and `expf` underflows. On the crunchy Opteron 6272s that path took over half of the blend
time (perf: >50% of render_seq in libm). Train camera 0, seq, before -> after:
crunchy5 blend 169.4 s -> (to measure); 4-core Linux VM blend 8.8 s -> 3.8 s.

Checked: old vs new render_seq on Train camera 0 (1959x1090, black) and camera 150 (980 wide,
white), and new render_par (4 threads) vs old render_seq, all `identical,yes`.

## Ordering and determinism

- **Rule (final):** records are sorted by `key = (tile_id << 32) | float_bits(depth)` with ties
  broken by **Gaussian id**, using an explicit comparison on the pair (key, id) (`operator<` on
  `Record`). This is a strict total order, so every correct sort (`std::sort`, `parlay::sort`,
  per-tile sorts) gives the same order. Nothing depends on a sort being stable.
- render_par has two stage-4 implementations of this rule (`--variant a|b`, `src/par/render.cpp`):
  (a) one global `parlay::sort` on (key, id), then tile ranges by binary search; (b) a stable
  `parlay::counting_sort` by tile, whose bucket offsets are the tile ranges, then each tile sorted
  on its own by (key, id) (`std::sort`, or `parlay::sort` above 16384 records). Both give the
  same order, so the same image: checked bit-identical against render_seq.
- Depth is view-space z. The 0.2 cull guarantees z > 0, so its IEEE bits sort like unsigned ints.
- Records store the index into the visible-Gaussian array. Culling keeps the `.ply` order, so
  that index orders the same way as the original Gaussian id.
- How this relates to diff-gaussian-rasterization: it sorts with CUB `DeviceRadixSort::SortPairs`,
  which is stable, on pairs written in Gaussian-id order. So it also breaks ties by increasing
  id, but only implicitly. Our rule gives the same order and states it explicitly.
- Compiler flags for both binaries: `-O3 -ffp-contract=off -fno-fast-math` (+ `-march=native`).
  Never `-ffast-math`. seq and par share the per-element math, so on one machine they must match
  bit for bit. Different machines need not agree (see Checker, Pass/fail modes).

## Checker

`check A B [--tol T] [--min-psnr DB] [--heatmap PATH.png] [--worst K]` (`tools/check.cpp`).
Output is `key,value` lines. Exit 0 = pass, 1 = fail, 2 = bad usage or unreadable input,
including a size mismatch.

### Inputs
- `.pfm`: read with `read_pfm`, so row order is handled.
- `.npy`, for gsplat ground truth. Strict on purpose, nothing is converted:
  - dtype must be `<f4` (float32). `<f8`, `uint8` and anything else are rejected with a message.
  - `fortran_order: True` is rejected.
  - shape `(H, W, 3)` or `(3, H, W)`. The checker reports which layout it found
    (`npy HWC` / `npy CHW`).
  - A and B must have the same W×H, otherwise the checker stops instead of guessing.
- **The ground-truth script must save the float32 render before any clamping or uint8
  conversion.** Otherwise max error and the heatmap measure PNG/8-bit rounding, not the math.

### What it reports
- non-finite count in each image (any non-finite value fails the check)
- `identical`: whether every float is bit-identical, plus the count of identical values
- max abs error with its location (x, y, channel) and both values, mean abs error, RMSE.
  These are on the raw floats, not clamped.
- `psnr = 10·log10(1/MSE)` with both images **clamped to [0, 1] first**, as 3DGS evaluation
  does. MSE = 0 prints `psnr,inf`.
- mismatched pixels: pixels where any channel differs by more than `--tol` (at tol 0: is not
  bit-identical), and `first_diff_at`, the first value that is not bit-identical
- `psnr_if_b_flipped` and `psnr_if_b_bgr`: PSNR with B upside down, and with B's R and B
  channels swapped. If either is more than 3 dB better than the plain PSNR, the checker warns
  that B looks upside down or looks like BGR (the OpenCV mistake).
- `--worst K`: the K 16×16 tiles with the highest **mean** abs error (tiles with non-finite
  values first). Ranked by mean, not max: against gsplat, single pixels at Gaussian edges have
  large max errors everywhere, so max alone ranks noise.
- `--heatmap`: PNG of each pixel's largest channel error on a log scale, 1e-6 (blue) to
  1 (white). Black means bit-identical only: any difference, even 1 ulp or -0 vs +0, is at
  least blue. Non-finite values are magenta.

### Pass/fail modes
- **seq vs par** (default): `--tol 0` (the default) passes only if every float is **bit-identical**.
  -0 vs +0 fails, because it means the operations ran in a different order. With `--tol` > 0,
  values are compared: max abs error ≤ tol. **Bit-identity holds only when seq and par are built and run on the same machine with
  the same flags.** `std::exp` comes from the system math library, and Apple's and glibc's can
  differ in the last bit. Compare Mac seq with Mac par, or crunchy seq with crunchy par, never
  a Mac seq against a crunchy par, or a 1-ulp libm difference will look like a parallel bug.
- **seq vs gsplat**: `--min-psnr 30` passes iff PSNR ≥ 30 dB (the "real bug" floor in the next
  section). `--tol` is then only checked if given explicitly.

### Comparing with published numbers
The official 3DGS evaluation computes PSNR on the saved 8-bit PNGs, so published numbers
include rounding error. Ours is computed on floats and comes out slightly higher for the same
image. Do not compare our dB one to one with numbers from papers.

## Known differences from gsplat (ground truth)

The ground-truth images come from gsplat, which is not the renderer we port. These differences
were read from gsplat **v1.5.3** (`ProjectionEWA3DGSFused.cu`, `IntersectTile.cu`,
`RasterizeToPixels3DGSFwd.cu`, `Utils.cuh`). Each one makes small changes, mostly at Gaussian
edges and in dense regions. Together they should account for a PSNR somewhat below the
~45 dB+ of a same-renderer comparison. A gap that puts seq-vs-gsplat under ~30 dB, or visible
artifacts, means a real bug.

| | diff-gaussian-rasterization (ported, ours) | gsplat v1.5.3 |
|---|---|---|
| Screen radius | one radius, `ceil(3·sqrt(λ_max))` | separate x/y radii `ceil(k·sqrt(Σ'ₓₓ))`, `ceil(k·sqrt(Σ'ᵧᵧ))`, with opacity-aware `k = min(3.33, sqrt(2·ln(255·opacity)))` |
| Tile overlap | `trunc((p − r)/16)` to `trunc((p + r + 15)/16)` | `floor((p − r)/16)` to `ceil((p + r)/16)`, per axis |
| Extra culls | none | Gaussians with opacity < 1/255, boxes entirely off-screen, z > far plane |
| Near cull | z ≤ 0.2 | z < `near_plane` (default 0.01) |
| Degenerate cov | det == 0 | det ≤ 0 |
| Alpha cap | 0.99 | 0.999 |
| Early stop | T·(1−α) < 1e-4 | T·(1−α) ≤ 1e-4 |
| exp | `std::exp` | `__expf` (fast intrinsic) |

What stays the same, provided the ground-truth script passes these settings:
- **intrinsics:** K with `cx = W/2`, `cy = H/2`. gsplat samples at `j + 0.5`, which gives the same
  pixel positions as our integer centers with `(W−1)/2`.
- **2D blur:** `eps2d = 0.3` and `rasterize_mode="classic"` (no antialiasing compensation).
- **SH and background:** `sh_degree=3` and a black background. The SH math, the +0.5 and the
  clamp are the same.

Passing `near_plane=0.2` also removes the near-cull difference.
