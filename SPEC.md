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
- **Principal point:** always the image center, as in the 3DGS reference. In the reference's pixel
  coordinates (pixel (i, j) has its center at the integers (i, j); `ndc2Pix` in `forward.cu`), a
  camera-space point (x, y, z) lands at
  `px = fx·x/z + (W−1)/2`, `py = fy·y/z + (H−1)/2`.
  This is the same point as (W/2, H/2) when pixel *edges* are at the integers. A half-pixel slip
  here costs PSNR against the reference.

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
- **Reference images** (gsplat / 3DGS `.npy` or `.png`) are row 0 = top. Before writing one to PFM
  for the checker, convert it to `(H, W, 3)` float32. The original 3DGS `render.py` gives
  `(3, H, W)`, so transpose that. Then write it top-to-bottom through `write_pfm` (or `np.flipud`
  it before writing the raw PFM rows), otherwise the comparison is upside down.

### PNG: preview only, never compared
8-bit RGB, row 0 = top. Each value is clamped to [0, 1] (NaN → 0), multiplied by 255 and
rounded. No gamma correction. Written with `stb_image_write` (vendored in `third_party/stb/`).

## Blending constants

These are in `include/splat/kernels.hpp` and shared by both renderers.

| Constant | Value | Meaning |
|---|---|---|
| `ALPHA_MAX` | 0.99 | α = min(0.99, opacity · exp(−½ dᵀ·conic·d)) |
| `ALPHA_MIN` | 1/255 | skip the Gaussian at this pixel if α < 1/255 |
| `T_MIN` | 1e-4 | stop blending the pixel when T < 1e-4 |
| `LOWPASS` | 0.3 | added to the diagonal of the 2D covariance |
| `TILE` | 16 | tile size in pixels |

## Ordering and determinism

- Blend front to back in depth order, breaking ties by Gaussian id. *How the tie-break is realized
  (sort on (key, id) pairs, or a stable sort over id-ordered records) is still to be decided (L3).*
- Compiler flags for both binaries: `-O3 -ffp-contract=off -fno-fast-math` (+ `-march=native`).
  Never `-ffast-math`. seq and par share the per-element math, so they should match bit for bit.
