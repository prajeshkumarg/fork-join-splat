#pragma once
// Per-element math shared by seq and par (ported from diff-gaussian-rasterization
// forward.cu / auxiliary.h). Orchestration (loops, sort, scheduling) is NOT shared.
#include "splat/types.hpp"

namespace splat {

// Blending constants (SPEC.md).
constexpr float ALPHA_MAX       = 0.99f;
constexpr float ALPHA_MIN       = 1.0f / 255.0f;
constexpr float T_MIN           = 1e-4f;
constexpr float LOWPASS         = 0.3f;

// TODO(I2): project_one(g, i, cam) -> Projected
// TODO(I2): eval_sh(g, i, dir) -> rgb
// TODO(I2): blend_pixel(...)

}  // namespace splat
