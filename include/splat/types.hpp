#pragma once
// Shared data types for seq and par. Plain structs, no ParlayLib here.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace splat {

constexpr int TILE = 16;                   // 16x16 pixel tiles
constexpr int SH_COEFFS = 16;              // degree-3 SH: 1 DC + 15 rest, per channel

// Scene as loaded from the .ply, structure-of-arrays, activations already applied
// (exp on scales, sigmoid on opacity, normalized quaternion). See load_ply().
struct Gaussians {
  std::size_t n = 0;
  int sh_degree = 0;                       // 0..3, from the number of f_rest properties
  int sh_coeffs = 1;                       // (sh_degree+1)^2

  std::vector<float> x, y, z;              // mean
  std::vector<float> sx, sy, sz;           // scale (after exp)
  std::vector<float> qw, qx, qy, qz;       // rotation (normalized, w first)
  std::vector<float> opacity;              // after sigmoid
  std::vector<float> sh;                   // n * sh_coeffs * 3, index (i*sh_coeffs + k)*3 + c
                                           // k=0 is DC; same [n][coeff][rgb] layout as forward.cu
};

// Pinhole camera, OpenCV/COLMAP axes (x right, y down, z forward). The principal point
// is always the image center (see SPEC.md "Camera"), so there is no cx/cy field.
struct Camera {
  int index = 0;                           // position in cameras.json (== its "id" in 3DGS files)
  std::string name;                        // "img_name" from cameras.json
  int width = 0, height = 0;               // render resolution (after --width/--height)
  float fx = 0, fy = 0;                    // focal lengths in pixels, scaled to width/height
  std::array<float, 9> R_w2c{};            // world-to-camera rotation, row-major
  std::array<float, 3> t_w2c{};            // world-to-camera translation
  std::array<float, 3> center{};           // camera position in world space (for SH view dir)
};

// Per-Gaussian result of stage 1 (project).
struct Projected {
  float px, py;                            // pixel-space center
  float conic_a, conic_b, conic_c;         // inverse 2D covariance (symmetric)
  float depth;                             // view-space z
  int radius;                              // pixels, 0 = culled
  float r, g, b;                           // view-dependent color
  float opacity;
};

// One (tile, Gaussian) pair from stage 3. `id` indexes the array of visible Gaussians. That
// array keeps the original .ply order, so ordering by `id` is the same as ordering by Gaussian id.
struct Record {
  std::uint64_t key;                       // | tile id (32) | depth bits (32) |, see record_key()
  std::uint32_t id;
};

// The blend order (SPEC.md "Ordering"): by key (tile, then depth), ties by Gaussian id.
// This is a strict total order on records, so any correct sort gives the same result.
inline bool operator<(const Record& a, const Record& b) {
  return a.key != b.key ? a.key < b.key : a.id < b.id;
}

// Float32 RGB image, row-major, interleaved.
struct Image {
  int width = 0, height = 0;
  std::vector<float> rgb;                  // width * height * 3
  Image() = default;
  Image(int w, int h) : width(w), height(h), rgb(std::size_t(w) * h * 3, 0.f) {}
};

}  // namespace splat
