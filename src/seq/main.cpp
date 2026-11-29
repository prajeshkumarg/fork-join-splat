// render_seq: single-threaded baseline. Own loops + std::sort, no ParlayLib.
// Shares only the per-element math (kernels.hpp) and I/O with render_par.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <vector>

#include "splat/camera.hpp"
#include "splat/cli.hpp"
#include "splat/image_io.hpp"
#include "splat/kernels.hpp"
#include "splat/ply.hpp"
#include "splat/timer.hpp"

namespace {

// The five stages. Prints "stage,ms" for each, then "total,ms".
splat::Image render(const splat::Gaussians& g, const splat::Camera& cam, const std::array<float, 3>& bg) {
  const splat::View v = splat::make_view(cam);
  const int n_tiles = v.tiles_x * v.tiles_y;
  splat::StageTimer timer;
  double total = 0;

  // 1+2. project and cull: visible Gaussians in .ply order.
  std::vector<splat::Projected> vis;
  vis.reserve(g.n);
  for (std::size_t i = 0; i < g.n; ++i) {
    splat::Projected p;
    if (splat::project_one(g, i, v, p)) vis.push_back(p);
  }
  total += timer.lap("project");

  // 3. bin: one record per (tile, visible Gaussian). Count first so the array is sized once.
  std::size_t m = 0;
  for (const auto& p : vis) m += splat::tile_rect(p.px, p.py, p.radius, v).area();
  std::vector<splat::Record> rec;
  rec.reserve(m);
  for (std::size_t id = 0; id < vis.size(); ++id) {
    const auto& p = vis[id];
    const splat::TileRect r = splat::tile_rect(p.px, p.py, p.radius, v);
    for (int ty = r.y0; ty < r.y1; ++ty)
      for (int tx = r.x0; tx < r.x1; ++tx)
        rec.push_back({splat::record_key(ty * v.tiles_x + tx, p.depth), static_cast<std::uint32_t>(id)});
  }
  total += timer.lap("bin");

  // 4. sort by (key, id).
  std::sort(rec.begin(), rec.end());
  total += timer.lap("sort");

  // Tile t's records are rec[start[t], start[t+1]).
  std::vector<std::size_t> start(static_cast<std::size_t>(n_tiles) + 1);
  std::size_t j = 0;
  for (int t = 0; t < n_tiles; ++t) {
    while (j < m && (rec[j].key >> 32) < static_cast<std::uint64_t>(t)) ++j;
    start[t] = j;
  }
  start[n_tiles] = m;
  total += timer.lap("ranges");

  // 5. blend, tile by tile.
  splat::Image img(v.W, v.H);
  for (int t = 0; t < n_tiles; ++t)
    splat::blend_tile(t, rec.data() + start[t], rec.data() + start[t + 1], vis.data(), v, bg, img.rgb.data());
  total += timer.lap("blend");

  std::printf("total,%.3f\n", total);
  std::printf("visible %zu of %zu Gaussians, %zu records, %d tiles\n", vis.size(), g.n, m, n_tiles);
  return img;
}

}  // namespace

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
