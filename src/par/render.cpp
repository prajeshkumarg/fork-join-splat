#include "par/render.hpp"

#include <algorithm>
#include <chrono>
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

namespace {
// Variant B: tiles with more records than this are sorted with parlay::sort instead of std::sort.
constexpr std::ptrdiff_t kParallelTileSort = 1 << 14;
}  // namespace

// The five stages. Stage names match render_seq.
Image render(const Gaussians& g, const Camera& cam, const std::array<float, 3>& bg, RenderStats* stats,
             bool verbose, SortVariant variant) {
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

  // 4. sort by (key, id). Afterwards tile t's records are rec[start[t], start[t+1]); an empty
  // tile has start[t] == start[t+1].
  parlay::sequence<std::size_t> start;
  if (variant == SortVariant::A) {
    // 4a. one global sort, then binary search for the first record whose tile is >= t.
    parlay::sort_inplace(rec);
    total += timer.lap("sort");
    start = parlay::tabulate(n_tiles + 1, [&](std::size_t t) -> std::size_t {
      return std::lower_bound(rec.begin(), rec.end(), t,
                              [](const Record& a, std::size_t tile) { return (a.key >> 32) < tile; }) -
             rec.begin();
    });
    total += timer.lap("ranges");
  } else {
    // 4b. stable counting sort by tile. The bucket offsets are the tile ranges. Records were
    // written in visible-id order, so inside a tile they are still in id order (not relied on:
    // the per-tile sort uses the full (key, id) order).
    const auto t0 = std::chrono::steady_clock::now();
    auto parted = parlay::counting_sort(rec, n_tiles, [](const Record& r) { return r.key >> 32; });
    rec = std::move(parted.first);
    parlay::sequence<std::size_t> offs = std::move(parted.second);
    const auto t1 = std::chrono::steady_clock::now();
    // Then each tile on its own, one task per tile (sizes vary a lot). A tile above
    // kParallelTileSort records is sorted with parlay::sort, so one huge tile is not one long
    // sequential task.
    parlay::parallel_for(0, n_tiles, [&](std::size_t t) {
      const auto first = rec.begin() + offs[t], last = rec.begin() + offs[t + 1];
      if (last - first > kParallelTileSort)
        parlay::sort_inplace(parlay::make_slice(first, last));
      else
        std::sort(first, last);
    }, 1);
    const auto t2 = std::chrono::steady_clock::now();
    total += timer.lap("sort");
    start = std::move(offs);
    total += timer.lap("ranges");
    if (verbose)
      std::printf("sort b: partition %.3f ms + tile sorts %.3f ms\n",
                  std::chrono::duration<double, std::milli>(t1 - t0).count(),
                  std::chrono::duration<double, std::milli>(t2 - t1).count());
  }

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
