#pragma once
// Per-element math shared by seq and par. Orchestration (loops, sort, scheduling) is NOT shared.
//
// Ported from diff-gaussian-rasterization @ 9c5c2028 (the commit gaussian-splatting pins),
// cuda_rasterizer/forward.cu and auxiliary.h, with antialiasing off. The port follows the CUDA
// code statement by statement, including glm's column-major matrices (Mat3 below), so each
// function can be checked against its original side by side. See SPEC.md for the conventions.
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "splat/types.hpp"

namespace splat {

// ---------------------------------------------------------------------------------------------
// Constants (SPEC.md "Blending constants" and "Culling").
// ---------------------------------------------------------------------------------------------
constexpr float ALPHA_MAX   = 0.99f;          // alpha = min(0.99, ...)
constexpr float ALPHA_MIN   = 1.0f / 255.0f;  // skip if alpha < 1/255
constexpr float T_MIN       = 1e-4f;          // stop, exclusive: if T*(1-alpha) < 1e-4
constexpr float LOWPASS     = 0.3f;           // h_var added to the 2D covariance diagonal
constexpr float NEAR_CULL   = 0.2f;           // in_frustum: cull if view z <= 0.2
constexpr float FRUSTUM_PAD = 1.3f;           // computeCov2D clamps tx/tz to 1.3 * tan_fov
constexpr float EXP_SKIP    = -6.0f;          // skip exp: alpha <= exp(-6) < ALPHA_MIN (see blend_pixel)

constexpr float SH_C0 = 0.28209479177387814f;
constexpr float SH_C1 = 0.4886025119029199f;
constexpr float SH_C2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
                            -1.0925484305920792f, 0.5462742152960396f};
constexpr float SH_C3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
                            0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
                            -0.5900435899266435f};

// ---------------------------------------------------------------------------------------------
// Per-camera values, computed once per render.
// ---------------------------------------------------------------------------------------------
struct View {
  int W = 0, H = 0;
  int tiles_x = 0, tiles_y = 0;
  float fx = 0, fy = 0;
  float tan_fovx = 0, tan_fovy = 0;   // W / (2 fx), H / (2 fy)
  float inv_tan_fovx = 0, inv_tan_fovy = 0;  // projection matrix entries P[0][0], P[1][1]
  std::array<float, 9> R{};           // world-to-camera rotation, row-major
  std::array<float, 3> t{};
  std::array<float, 3> campos{};
};

inline View make_view(const Camera& cam) {
  View v;
  v.W = cam.width;
  v.H = cam.height;
  v.tiles_x = (cam.width + TILE - 1) / TILE;
  v.tiles_y = (cam.height + TILE - 1) / TILE;
  v.fx = cam.fx;
  v.fy = cam.fy;
  // The reference gets tan_fov from FoV = 2*atan(W/(2f)) in Python doubles: that is W/(2f).
  v.tan_fovx = static_cast<float>(cam.width / (2.0 * cam.fx));
  v.tan_fovy = static_cast<float>(cam.height / (2.0 * cam.fy));
  v.inv_tan_fovx = static_cast<float>(2.0 * cam.fx / cam.width);
  v.inv_tan_fovy = static_cast<float>(2.0 * cam.fy / cam.height);
  v.R = cam.R_w2c;
  v.t = cam.t_w2c;
  v.campos = cam.center;
  return v;
}

// ---------------------------------------------------------------------------------------------
// Small helpers that copy the CUDA/glm semantics the reference relies on.
// ---------------------------------------------------------------------------------------------

// glm::mat3: column-major, m[col][row]; the 9-value constructor fills column by column.
struct Mat3 {
  float m[3][3];
  static Mat3 cols(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    return Mat3{{{a, b, c}, {d, e, f}, {g, h, i}}};
  }
};
// glm operator*: result[c][r] = A[0][r]*B[c][0] + A[1][r]*B[c][1] + A[2][r]*B[c][2].
inline Mat3 operator*(const Mat3& A, const Mat3& B) {
  Mat3 out;
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r)
      out.m[c][r] = A.m[0][r] * B.m[c][0] + A.m[1][r] * B.m[c][1] + A.m[2][r] * B.m[c][2];
  return out;
}
inline Mat3 transpose(const Mat3& A) {
  Mat3 out;
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) out.m[c][r] = A.m[r][c];
  return out;
}

// CUDA float->int conversion (cvt.rzi.s32.f32): truncate toward zero, saturate, NaN -> 0.
// A plain C++ cast is undefined behavior out of range.
inline int f2i_sat(float f) {
  if (!(f == f)) return 0;
  if (f >= 2147483648.0f) return INT_MAX;
  if (f <= -2147483648.0f) return INT_MIN;
  return static_cast<int>(f);
}

// auxiliary.h ndc2Pix. The 1.0 literals are doubles, so the reference computes this in double.
inline float ndc2pix(float v, int S) {
  return static_cast<float>(((v + 1.0) * S - 1.0) * 0.5);
}

// Tiles [x0, x1) x [y0, y1) that a Gaussian's square of half-size `radius` touches
// (auxiliary.h getRect). Empty when x0 == x1 or y0 == y1.
struct TileRect {
  int x0, y0, x1, y1;
  [[nodiscard]] std::size_t area() const {
    return static_cast<std::size_t>(x1 - x0) * static_cast<std::size_t>(y1 - y0);
  }
};

inline TileRect tile_rect(float px, float py, int radius, const View& v) {
  const float r = static_cast<float>(radius);
  TileRect t;
  t.x0 = std::min(v.tiles_x, std::max(0, f2i_sat((px - r) / TILE)));
  t.y0 = std::min(v.tiles_y, std::max(0, f2i_sat((py - r) / TILE)));
  t.x1 = std::min(v.tiles_x, std::max(0, f2i_sat((px + r + TILE - 1) / TILE)));
  t.y1 = std::min(v.tiles_y, std::max(0, f2i_sat((py + r + TILE - 1) / TILE)));
  return t;
}

// Sort key: | tile id (32 bits) | depth bits (32 bits) |. depth > NEAR_CULL > 0, so its IEEE
// bits order the same way as the float values.
inline std::uint64_t record_key(int tile, float depth) {
  std::uint32_t bits;
  std::memcpy(&bits, &depth, sizeof bits);
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(tile)) << 32) | bits;
}

// ---------------------------------------------------------------------------------------------
// Stage 1: project one Gaussian (preprocessCUDA). Returns false if it is culled.
// ---------------------------------------------------------------------------------------------

// computeCov3D (scale_modifier = 1). The quaternion is already normalized at load.
inline void compute_cov3d(float sx, float sy, float sz, float qw, float qx, float qy, float qz,
                          float cov3d[6]) {
  Mat3 S = Mat3::cols(1, 0, 0, 0, 1, 0, 0, 0, 1);
  S.m[0][0] = 1.0f * sx;
  S.m[1][1] = 1.0f * sy;
  S.m[2][2] = 1.0f * sz;

  const float r = qw, x = qx, y = qy, z = qz;
  const Mat3 R = Mat3::cols(
      1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
      2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
      2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y));

  const Mat3 M = S * R;
  const Mat3 Sigma = transpose(M) * M;
  cov3d[0] = Sigma.m[0][0];
  cov3d[1] = Sigma.m[0][1];
  cov3d[2] = Sigma.m[0][2];
  cov3d[3] = Sigma.m[1][1];
  cov3d[4] = Sigma.m[1][2];
  cov3d[5] = Sigma.m[2][2];
}

// computeCov2D. `p_view` is the camera-space mean (the reference recomputes it from the mean).
// Returns the upper triangle {xx, xy, yy}.
inline std::array<float, 3> compute_cov2d(const float p_view[3], const float cov3d[6], const View& v) {
  float tx = p_view[0], ty = p_view[1];
  const float tz = p_view[2];

  const float limx = FRUSTUM_PAD * v.tan_fovx;
  const float limy = FRUSTUM_PAD * v.tan_fovy;
  const float txtz = tx / tz;
  const float tytz = ty / tz;
  tx = std::min(limx, std::max(-limx, txtz)) * tz;
  ty = std::min(limy, std::max(-limy, tytz)) * tz;

  const Mat3 J = Mat3::cols(v.fx / tz, 0.0f, -(v.fx * tx) / (tz * tz),
                            0.0f, v.fy / tz, -(v.fy * ty) / (tz * tz),
                            0, 0, 0);
  // The reference builds W from the column-major viewmatrix; with our row-major R that is
  // simply R's elements in order, as columns.
  const auto& R = v.R;
  const Mat3 W = Mat3::cols(R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8]);
  const Mat3 T = W * J;
  const Mat3 Vrk = Mat3::cols(cov3d[0], cov3d[1], cov3d[2],
                              cov3d[1], cov3d[3], cov3d[4],
                              cov3d[2], cov3d[4], cov3d[5]);
  const Mat3 cov = transpose(T) * transpose(Vrk) * T;
  return {cov.m[0][0], cov.m[0][1], cov.m[1][1]};
}

// computeColorFromSH: view-dependent color, + 0.5, clamped at 0. `deg` is the active SH degree,
// `coeffs` the per-Gaussian stride (max_coeffs in the reference).
inline std::array<float, 3> eval_sh(const Gaussians& g, std::size_t i, const View& v) {
  const int deg = g.sh_degree;
  float dir[3] = {g.x[i] - v.campos[0], g.y[i] - v.campos[1], g.z[i] - v.campos[2]};
  const float len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  dir[0] = dir[0] / len;
  dir[1] = dir[1] / len;
  dir[2] = dir[2] / len;
  const float x = dir[0], y = dir[1], z = dir[2];
  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, yz = y * z, xz = x * z;

  const float* sh = &g.sh[i * static_cast<std::size_t>(g.sh_coeffs) * 3];
  auto k = [&](int coeff, int c) { return sh[coeff * 3 + c]; };

  std::array<float, 3> out;
  for (int c = 0; c < 3; ++c) {
    float result = SH_C0 * k(0, c);
    if (deg > 0) {
      result = result - SH_C1 * y * k(1, c) + SH_C1 * z * k(2, c) - SH_C1 * x * k(3, c);
      if (deg > 1) {
        result = result +
                 SH_C2[0] * xy * k(4, c) +
                 SH_C2[1] * yz * k(5, c) +
                 SH_C2[2] * (2.0f * zz - xx - yy) * k(6, c) +
                 SH_C2[3] * xz * k(7, c) +
                 SH_C2[4] * (xx - yy) * k(8, c);
        if (deg > 2) {
          result = result +
                   SH_C3[0] * y * (3.0f * xx - yy) * k(9, c) +
                   SH_C3[1] * xy * z * k(10, c) +
                   SH_C3[2] * y * (4.0f * zz - xx - yy) * k(11, c) +
                   SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * k(12, c) +
                   SH_C3[4] * x * (4.0f * zz - xx - yy) * k(13, c) +
                   SH_C3[5] * z * (xx - yy) * k(14, c) +
                   SH_C3[6] * x * (xx - 3.0f * yy) * k(15, c);
        }
      }
    }
    result += 0.5f;
    out[c] = std::max(result, 0.0f);
  }
  return out;
}

// preprocessCUDA for Gaussian i. On success fills `out` and returns true. Culled when:
// view z <= 0.2, the blurred 2D covariance has det == 0, or the tile rectangle is empty.
inline bool project_one(const Gaussians& g, std::size_t i, const View& v, Projected& out) {
  // in_frustum: transformPoint4x3 with the view matrix.
  const auto& R = v.R;
  const float px = g.x[i], py = g.y[i], pz = g.z[i];
  const float p_view[3] = {
      R[0] * px + R[1] * py + R[2] * pz + v.t[0],
      R[3] * px + R[4] * py + R[5] * pz + v.t[1],
      R[6] * px + R[7] * py + R[8] * pz + v.t[2],
  };
  if (p_view[2] <= NEAR_CULL) return false;

  // Perspective projection to NDC: p_hom = P * p_view, so p_hom.x = x / tan_fovx and p_hom.w = z.
  const float p_w = 1.0f / (p_view[2] + 0.0000001f);
  const float ndc_x = (v.inv_tan_fovx * p_view[0]) * p_w;
  const float ndc_y = (v.inv_tan_fovy * p_view[1]) * p_w;

  float cov3d[6];
  compute_cov3d(g.sx[i], g.sy[i], g.sz[i], g.qw[i], g.qx[i], g.qy[i], g.qz[i], cov3d);
  std::array<float, 3> cov = compute_cov2d(p_view, cov3d, v);

  cov[0] += LOWPASS;
  cov[2] += LOWPASS;
  const float det = cov[0] * cov[2] - cov[1] * cov[1];
  if (det == 0.0f) return false;
  const float det_inv = 1.f / det;

  const float mid = 0.5f * (cov[0] + cov[2]);
  const float lambda1 = mid + std::sqrt(std::max(0.1f, mid * mid - det));
  const float lambda2 = mid - std::sqrt(std::max(0.1f, mid * mid - det));
  const float my_radius = std::ceil(3.f * std::sqrt(std::max(lambda1, lambda2)));
  const float img_x = ndc2pix(ndc_x, v.W);
  const float img_y = ndc2pix(ndc_y, v.H);
  const int radius = f2i_sat(my_radius);  // the reference passes the float into an int parameter
  if (tile_rect(img_x, img_y, radius, v).area() == 0) return false;

  const std::array<float, 3> rgb = eval_sh(g, i, v);

  out.px = img_x;
  out.py = img_y;
  out.conic_a = cov[2] * det_inv;
  out.conic_b = -cov[1] * det_inv;
  out.conic_c = cov[0] * det_inv;
  out.depth = p_view[2];
  out.radius = radius;
  out.r = rgb[0];
  out.g = rgb[1];
  out.b = rgb[2];
  out.opacity = g.opacity[i];
  return true;
}

// ---------------------------------------------------------------------------------------------
// Stage 5: blend (renderCUDA). Records [begin, end) are one tile's records in sorted order.
// ---------------------------------------------------------------------------------------------

// One pixel at integer coordinates (x, y): pixel centers are at integers, as in renderCUDA.
inline void blend_pixel(int x, int y, const Record* begin, const Record* end, const Projected* vis,
                        const std::array<float, 3>& bg, float* rgb_out) {
  const float pixf_x = static_cast<float>(x), pixf_y = static_cast<float>(y);
  float T = 1.0f;
  float C[3] = {0.f, 0.f, 0.f};
  for (const Record* rec = begin; rec != end; ++rec) {
    const Projected& p = vis[rec->id];
    const float dx = p.px - pixf_x;
    const float dy = p.py - pixf_y;
    const float power = -0.5f * (p.conic_a * dx * dx + p.conic_c * dy * dy) - p.conic_b * dx * dy;
    if (power > 0.0f) continue;
    // Output-preserving shortcut (not in the reference): opacity <= 1, so for power < -6 we get
    // alpha <= exp(-6) ~= 0.0025 < ALPHA_MIN (1/255 ~= 0.0039) and the Gaussian would be skipped
    // below anyway. Skipping before std::exp avoids slow underflowing expf calls (on the crunchy
    // Opterons over half the blend time). Same image bit for bit; see SPEC.md.
    if (power < EXP_SKIP) continue;

    const float alpha = std::min(ALPHA_MAX, p.opacity * std::exp(power));
    if (alpha < ALPHA_MIN) continue;
    const float test_T = T * (1 - alpha);
    if (test_T < T_MIN) break;  // exclusive: this Gaussian is not blended

    C[0] += p.r * alpha * T;
    C[1] += p.g * alpha * T;
    C[2] += p.b * alpha * T;
    T = test_T;
  }
  for (int c = 0; c < 3; ++c) rgb_out[c] = C[c] + T * bg[c];
}

// All pixels of tile `tile`. `img` is W*H*3 floats, row-major, row 0 = top.
inline void blend_tile(int tile, const Record* begin, const Record* end, const Projected* vis,
                       const View& v, const std::array<float, 3>& bg, float* img) {
  const int x0 = (tile % v.tiles_x) * TILE, y0 = (tile / v.tiles_x) * TILE;
  const int x1 = std::min(x0 + TILE, v.W), y1 = std::min(y0 + TILE, v.H);
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x)
      blend_pixel(x, y, begin, end, vis, bg, &img[(static_cast<std::size_t>(y) * v.W + x) * 3]);
}

}  // namespace splat
