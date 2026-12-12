// render_par: ParlayLib renderer. Threads via PARLAY_NUM_THREADS. --variant a (default) sorts
// all records at once; --variant b partitions by tile, then sorts each tile (see render.hpp).
// The pipeline itself is in render.cpp (shared with render_orbit). Shares only the per-element
// math (kernels.hpp) and I/O with render_seq.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <parlay/parallel.h>

#include "par/render.hpp"
#include "splat/camera.hpp"
#include "splat/cli.hpp"
#include "splat/image_io.hpp"
#include "splat/ply.hpp"

int main(int argc, char** argv) try {
  // --variant is render_par's own flag; everything else goes to the shared parser.
  splat::par::SortVariant variant = splat::par::SortVariant::A;
  std::vector<char*> rest{argv[0]};
  for (int a = 1; a < argc; ++a) {
    const std::string_view arg = argv[a];
    if (arg == "--help" || arg == "-h") {
      std::fprintf(stderr, "render_par extra flag:\n  --variant a|b    stage-4 sort, default a (see render.hpp)\n");
      rest.push_back(argv[a]);
    } else if (arg == "--variant") {
      const std::string_view v = a + 1 < argc ? argv[++a] : "";
      if (v == "a") variant = splat::par::SortVariant::A;
      else if (v == "b") variant = splat::par::SortVariant::B;
      else {
        std::fprintf(stderr, "render_par: --variant expects a or b, got '%s'\n", std::string(v).c_str());
        return 2;
      }
    } else {
      rest.push_back(argv[a]);
    }
  }
  const splat::Options opt = splat::parse_options(static_cast<int>(rest.size()), rest.data(), "render_par");

  // Camera first: a bad --camera fails before the ~0.4 s scene load.
  std::optional<splat::Camera> cam;
  if (!opt.cameras.empty()) cam = splat::load_camera(opt.cameras, opt.camera, opt.width, opt.height);
  if (!cam && !opt.info) {
    std::fprintf(stderr, "render_par: no cameras file; pass --scene DIR or --cameras FILE\n");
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
  // Asking for the worker count also starts the scheduler, so thread startup is not timed.
  std::printf("workers,%zu\n", static_cast<std::size_t>(parlay::num_workers()));

  std::printf("sort variant %c\n", variant == splat::par::SortVariant::A ? 'a' : 'b');
  const splat::Image img = splat::par::render(g, *cam, opt.bg, nullptr, true, variant);

  std::size_t nonfinite = 0;
  for (float x : img.rgb) nonfinite += !std::isfinite(x);
  std::printf("non-finite values in image: %zu\n", nonfinite);

  if (opt.out.has_parent_path()) std::filesystem::create_directories(opt.out.parent_path());
  auto pfm = opt.out, png = opt.out;
  pfm += ".pfm";
  png += ".png";
  splat::write_pfm(pfm, img);
  splat::write_png(png, img);
  std::printf("wrote %s and %s\n", pfm.string().c_str(), png.string().c_str());
  return nonfinite == 0 ? 0 : 3;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
