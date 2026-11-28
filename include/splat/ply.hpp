#pragma once
// Binary little-endian .ply reader for trained 3DGS scenes.
#include <filesystem>
#include "splat/types.hpp"

namespace splat {

// Loads a trained 3DGS .ply into SoA form and applies the activations at load time:
//   scale   = exp(scale_k)            (stored as log-scale)
//   opacity = sigmoid(opacity)        (stored as a logit)
//   rot     = normalize(rot_0..3)     (w, x, y, z order)
// Properties are looked up by name, so extra ones (nx, ny, nz) and order don't matter.
// Throws std::runtime_error with a readable message on any format problem.
[[nodiscard]] Gaussians load_ply(const std::filesystem::path& path);

// data/<scene>  ->  data/<scene>/point_cloud/iteration_<iter>/point_cloud.ply
[[nodiscard]] std::filesystem::path scene_ply_path(const std::filesystem::path& scene_dir,
                                                   int iteration = 30000);

// Prints n, SH degree and value ranges (for the I1 sanity check).
void print_stats(const Gaussians& g);

}  // namespace splat
