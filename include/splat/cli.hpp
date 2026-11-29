#pragma once
// Command line shared by render_seq and render_par. The same flags mean the same thing in
// both binaries. Only I/O setup is shared, never the render orchestration.
#include <array>
#include <filesystem>

namespace splat {

struct Options {
  std::filesystem::path ply;      // resolved: --ply, or the --scene default
  std::filesystem::path cameras;  // resolved: --cameras, or <scene>/cameras.json; empty if neither
  std::filesystem::path out;      // output base path without extension (writes .pfm and .png)
  int iter = 30000;
  int camera = 0;
  int width = 0, height = 0;      // 0 = not given (see load_camera)
  std::array<float, 3> bg{0.f, 0.f, 0.f};
  bool info = false;
};

// Parses argv. On a bad or missing flag it prints the problem and usage, then exits with
// status 2. --help prints usage and exits with status 0.
[[nodiscard]] Options parse_options(int argc, char** argv, const char* prog);

}  // namespace splat
