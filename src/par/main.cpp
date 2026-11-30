// render_par: ParlayLib renderer, variant (a): one global sort. Threads via PARLAY_NUM_THREADS.
// Shares only the per-element math (kernels.hpp) and I/O with render_seq.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>

#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/sequence.h>

#include "splat/camera.hpp"
#include "splat/cli.hpp"
#include "splat/image_io.hpp"
#include "splat/kernels.hpp"
#include "splat/ply.hpp"
#include "splat/timer.hpp"

namespace {

// The five stages. Prints "stage,ms" with the same stage names as render_seq, then "total,ms".
splat::Image render(const splat::Gaussians& g, const splat::Camera& cam, const std::array<float, 3>& bg) {
  const splat::View v = splat::make_view(cam);
  const std::size_t n_tiles = static_cast<std::size_t>(v.tiles_x) * v.tiles_y;
  splat::StageTimer timer;
  double total = 0;

  // 1+2. project every Gaussian, then keep the visible ones. filter keeps the .ply order, so a
  // record's id here is the same as in render_seq.
  const auto all = parlay::tabulate(g.n, [&](std::size_t i) {
    std::optional<splat::Projected> p(std::in_place);
    if (!splat::project_one(g, i, v, *p)) p.reset();
    return p;
  });
  const auto visible = parlay::filter(parlay::iota<std::uint32_t>(static_cast<std::uint32_t>(g.n)),
                                      [&](std::uint32_t i) { return all[i].has_value(); });
  const auto vis = parlay::map(visible, [&](std::uint32_t i) { return *all[i]; });
  total += timer.lap("project");

  // 3. bin: count tiles per visible Gaussian, scan the counts into offsets, then each Gaussian
  // writes its records into its own slice of the array.
  auto offsets = parlay::map(vis, [&](const splat::Projected& p) {
    return splat::tile_rect(p.px, p.py, p.radius, v).area();
  });
  const std::size_t m = parlay::scan_inplace(offsets);
  auto rec = parlay::sequence<splat::Record>::uninitialized(m);
  parlay::parallel_for(0, vis.size(), [&](std::size_t id) {
    const auto& p = vis[id];
    const splat::TileRect r = splat::tile_rect(p.px, p.py, p.radius, v);
    std::size_t k = offsets[id];
    for (int ty = r.y0; ty < r.y1; ++ty)
      for (int tx = r.x0; tx < r.x1; ++tx)
        rec[k++] = {splat::record_key(ty * v.tiles_x + tx, p.depth), static_cast<std::uint32_t>(id)};
  });
  total += timer.lap("bin");

  // 4. sort by (key, id).
  parlay::sort_inplace(rec);
  total += timer.lap("sort");

  // Tile t's records are rec[start[t], start[t+1]): binary search for the first record whose
  // tile is >= t. An empty tile gets start[t] == start[t+1].
  const auto start = parlay::tabulate(n_tiles + 1, [&](std::size_t t) -> std::size_t {
    return std::lower_bound(rec.begin(), rec.end(), t,
                            [](const splat::Record& a, std::size_t tile) { return (a.key >> 32) < tile; }) -
           rec.begin();
  });
  total += timer.lap("ranges");

  // 5. blend: one task per tile (granularity 1, tiles cost very different amounts). Tiles are
  // disjoint pixel blocks, so there are no write conflicts.
  splat::Image img(v.W, v.H);
  parlay::parallel_for(0, n_tiles, [&](std::size_t t) {
    splat::blend_tile(static_cast<int>(t), rec.data() + start[t], rec.data() + start[t + 1], vis.data(), v, bg,
                      img.rgb.data());
  }, 1);
  total += timer.lap("blend");

  std::printf("total,%.3f\n", total);
  std::printf("visible %zu of %zu Gaussians, %zu records, %zu tiles\n", vis.size(), g.n, m, n_tiles);
  return img;
}

}  // namespace

int main(int argc, char** argv) try {
  const splat::Options opt = splat::parse_options(argc, argv, "render_par");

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

  const splat::Image img = render(g, *cam, opt.bg);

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
