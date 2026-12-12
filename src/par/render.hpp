#pragma once
// The ParlayLib render pipeline, variant (a): one global sort. Used by render_par and
// render_orbit. Threads come from PARLAY_NUM_THREADS.
#include <array>
#include <cstddef>

#include "splat/types.hpp"

namespace splat::par {

struct RenderStats {
  std::size_t visible = 0;           // Gaussians that survive culling
  std::size_t records = 0;           // (tile, Gaussian) pairs
  std::size_t tiles = 0;
  std::size_t max_tile_records = 0;  // records in the busiest tile
  double ms = 0;                     // sum of the five stage times (same as the printed "total")
};

// Renders one frame. verbose = true prints "stage,ms" for each stage, then "total,ms" and a
// "visible ..." line (render_par's output). verbose = false prints nothing. If stats is
// non-null it is filled in. max_tile_records is computed after the timed stages.
[[nodiscard]] Image render(const Gaussians& g, const Camera& cam, const std::array<float, 3>& bg,
                           RenderStats* stats = nullptr, bool verbose = true);

}  // namespace splat::par
