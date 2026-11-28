// render_seq: single-threaded baseline. Own loops + std::sort, no ParlayLib.
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string_view>

#include "splat/kernels.hpp"
#include "splat/ply.hpp"
#include "splat/timer.hpp"

namespace fs = std::filesystem;

namespace {
void usage() {
  std::fprintf(stderr,
               "usage: render_seq (--scene DIR [--iter N] | --ply FILE) [--info]\n"
               "  --scene DIR  e.g. data/train (uses DIR/point_cloud/iteration_N/point_cloud.ply)\n"
               "  --iter N     training iteration, default 30000\n"
               "  --info       load and print scene stats only\n");
}
}  // namespace

int main(int argc, char** argv) try {
  fs::path scene, ply;
  int iter = 30000;
  bool info = false;
  for (int a = 1; a < argc; ++a) {
    std::string_view arg = argv[a];
    auto next = [&]() -> const char* {
      if (a + 1 >= argc) { usage(); std::exit(2); }
      return argv[++a];
    };
    if (arg == "--scene") scene = next();
    else if (arg == "--ply") ply = next();
    else if (arg == "--iter") iter = std::stoi(next());
    else if (arg == "--info") info = true;
    else { usage(); return 2; }
  }
  if (ply.empty()) {
    if (scene.empty()) { usage(); return 2; }
    ply = splat::scene_ply_path(scene, iter);
  }

  auto t0 = std::chrono::steady_clock::now();
  const splat::Gaussians g = splat::load_ply(ply);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("loaded %s in %.1f ms\n", ply.string().c_str(), ms);

  if (info) { splat::print_stats(g); return 0; }
  std::printf("render: not implemented yet (I2)\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
