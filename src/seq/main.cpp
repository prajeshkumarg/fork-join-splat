// render_seq: single-threaded baseline. Own loops + std::sort, no ParlayLib.
#include <chrono>
#include <cstdio>
#include <exception>
#include <optional>

#include "splat/camera.hpp"
#include "splat/cli.hpp"
#include "splat/image_io.hpp"
#include "splat/kernels.hpp"
#include "splat/ply.hpp"
#include "splat/timer.hpp"

int main(int argc, char** argv) try {
  const splat::Options opt = splat::parse_options(argc, argv, "render_seq");

  // Camera first: a bad --camera fails before the ~0.4 s scene load.
  std::optional<splat::Camera> cam;
  if (!opt.cameras.empty()) cam = splat::load_camera(opt.cameras, opt.camera, opt.width, opt.height);
  if (!cam && !opt.info) {
    std::fprintf(stderr, "render_seq: no cameras file; pass --scene DIR or --cameras FILE\n");
    return 2;
  }

  auto t0 = std::chrono::steady_clock::now();
  const splat::Gaussians g = splat::load_ply(opt.ply);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("loaded %s in %.1f ms\n", opt.ply.string().c_str(), ms);

  if (opt.info) {
    splat::print_stats(g);
    if (cam) splat::print_camera(*cam);
    return 0;
  }
  splat::print_camera(*cam);
  std::printf("background %.3f,%.3f,%.3f\n", opt.bg[0], opt.bg[1], opt.bg[2]);
  std::printf("render: not implemented yet (I2); output will be %s.pfm and %s.png\n",
              opt.out.string().c_str(), opt.out.string().c_str());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
