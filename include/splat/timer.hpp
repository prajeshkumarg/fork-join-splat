#pragma once
// Tiny per-stage wall-clock timer. Prints "stage,ms" lines for the bench CSV.
#include <chrono>
#include <cstdio>

namespace splat {
class StageTimer {
  using clock = std::chrono::steady_clock;
  clock::time_point last_ = clock::now();
 public:
  void reset() { last_ = clock::now(); }
  double lap(const char* stage) {
    auto now = clock::now();
    double ms = std::chrono::duration<double, std::milli>(now - last_).count();
    std::printf("%s,%.3f\n", stage, ms);
    last_ = now;
    return ms;
  }
};
}  // namespace splat
