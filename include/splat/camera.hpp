#pragma once
// cameras.json reader (the file the 3DGS training code writes next to point_cloud/).
#include <filesystem>
#include <vector>
#include "splat/types.hpp"

namespace splat {

// Loads camera `index` (0-based position in the JSON array) from a 3DGS cameras.json.
// The file stores camera-to-world "rotation" (3x3, rows) and "position" (camera center);
// this inverts them into Camera::R_w2c / t_w2c.
//
// Resolution: width/height <= 0 means "not given".
//   neither given -> native size from the file
//   one given     -> the other follows the native aspect ratio (rounded)
//   both given    -> used as is
// fx is scaled by W/W0 and fy by H/H0, so the field of view stays the same.
// Throws std::runtime_error with a readable message on any problem.
[[nodiscard]] Camera load_camera(const std::filesystem::path& cameras_json, int index,
                                 int width = 0, int height = 0);

// Loads every camera in the file, in file order, with the same resolution rules as load_camera
// (each camera scaled from its own native size). Throws on any problem or on an empty file.
[[nodiscard]] std::vector<Camera> load_cameras(const std::filesystem::path& cameras_json,
                                               int width = 0, int height = 0);

// One line: index, name, resolution, focal lengths, center.
void print_camera(const Camera& cam);

}  // namespace splat
