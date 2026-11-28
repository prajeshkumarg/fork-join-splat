// render_par: ParlayLib implementation. Threads via PARLAY_NUM_THREADS.
#include <cstdio>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/sequence.h>
#include "splat/kernels.hpp"
#include "splat/timer.hpp"

int main(int argc, char** argv) {
  (void)argc; (void)argv;
  // Smoke test: proves ParlayLib compiles, links and runs on this machine.
  auto s = parlay::tabulate(1'000'000, [](long i) { return i; });
  long sum = parlay::reduce(s);
  std::printf("render_par: skeleton (I0). workers=%zu, smoke sum=%ld\n",
              (size_t)parlay::num_workers(), sum);
  return 0;
}
