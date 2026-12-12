#include "par/render.hpp"

#include <algorithm>
#include <cstdio>
#include <optional>

#include <parlay/delayed.h>
#include <parlay/monoid.h>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/sequence.h>

#include "splat/kernels.hpp"
#include "splat/timer.hpp"

namespace splat::par {

// The five stages. Stage names match render_seq.
Image render(const Gaussians& g, const Camera& cam, const std::array<float, 3>& bg, RenderStats* stats,
             bool verbose) {
  const View v = make_view(cam);
  const std::size_t n_tiles = static_cast<std::size_t>(v.tiles_x) * v.tiles_y;
  StageTimer timer(verbose);
  double total = 0;

  // 1+2. project every Gaussian, then keep the visible ones. filter keeps the .ply order, so a
  // record's id here is the same as in render_seq.
  const auto all = parlay::tabulate(g.n, [&](std::size_t i) {
    std::optional<Projected> p(std::in_place);
    if (!project_one(g, i, v, *p)) p.reset();
    return p;
  });
  const auto visible = parlay::filter(parlay::iota<std::uint32_t>(static_cast<std::uint32_t>(g.n)),
                                      [&](std::uint32_t i) { return all[i].has_value(); });
  const auto vis = parlay::map(visible, [&](std::uint32_t i) { return *all[i]; });
  total += timer.lap("project");

  // 3. bin: count tiles per visible Gaussian, scan the counts into offsets, then each Gaussian
  // writes its records into its own slice of the array.
  auto offsets = parlay::map(vis, [&](const Projected& p) {
    return tile_rect(p.px, p.py, p.radius, v).area();
  });
  const std::size_t m = parlay::scan_inplace(offsets);
  auto rec = parlay::sequence<Record>::uninitialized(m);
  parlay::parallel_for(0, vis.size(), [&](std::size_t id) {
    const auto& p = vis[id];
    const TileRect r = tile_rect(p.px, p.py, p.radius, v);
    std::size_t k = offsets[id];
    for (int ty = r.y0; ty < r.y1; ++ty)
      for (int tx = r.x0; tx < r.x1; ++tx)
        rec[k++] = {record_key(ty * v.tiles_x + tx, p.depth), static_cast<std::uint32_t>(id)};
  });
  total += timer.lap("bin");

  // 4. sort by (key, id).
  parlay::sort_inplace(rec);
  total += timer.lap("sort");

  // Tile t's records are rec[start[t], start[t+1]): binary search for the first record whose
  // tile is >= t. An empty tile gets start[t] == start[t+1].
  const auto start = parlay::tabulate(n_tiles + 1, [&](std::size_t t) -> std::size_t {
    return std::lower_bound(rec.begin(), rec.end(), t,
                            [](const Record& a, std::size_t tile) { return (a.key >> 32) < tile; }) -
           rec.begin();
  });
  total += timer.lap("ranges");

  // 5. blend: one task per tile (granularity 1, tiles cost very different amounts). Tiles are
  // disjoint pixel blocks, so there are no write conflicts.
  Image img(v.W, v.H);
  parlay::parallel_for(0, n_tiles, [&](std::size_t t) {
    blend_tile(static_cast<int>(t), rec.data() + start[t], rec.data() + start[t + 1], vis.data(), v, bg,
               img.rgb.data());
  }, 1);
  total += timer.lap("blend");

  if (verbose) {
    std::printf("total,%.3f\n", total);
    std::printf("visible %zu of %zu Gaussians, %zu records, %zu tiles\n", vis.size(), g.n, m, n_tiles);
  }
  if (stats) {
    stats->visible = vis.size();
    stats->records = m;
    stats->tiles = n_tiles;
    stats->max_tile_records = parlay::reduce(
        parlay::delayed::tabulate(n_tiles, [&](std::size_t t) { return start[t + 1] - start[t]; }),
        parlay::maxm<std::size_t>());
    stats->ms = total;
  }
  return img;
}

}  // namespace splat::par
