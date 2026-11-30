// check A B [--tol T] [--min-psnr DB] [--heatmap PATH] [--worst K]
//
// Compares two float32 RGB images (.pfm, or .npy for gsplat ground truth). See SPEC.md "Checker".
// Output is "key,value" lines. Exit 0 = pass, 1 = fail, 2 = bad usage or unreadable input.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "splat/image_io.hpp"
#include "splat/types.hpp"

namespace {

using splat::Image;

struct Args {
  std::filesystem::path a, b, heatmap;
  double tol = 0;
  bool tol_given = false;
  double min_psnr = 0;
  bool psnr_given = false;
  int worst = 0;
};

void usage(std::FILE* out) {
  std::fprintf(out,
               "usage: check A B [--tol T] [--min-psnr DB] [--heatmap PATH.png] [--worst K]\n"
               "  A, B           .pfm or .npy (float32, (H,W,3) or (3,H,W))\n"
               "  --tol T        max abs error allowed per value; 0 (default) = bit-identical\n"
               "  --min-psnr DB  pass on PSNR >= DB instead (for seq vs gsplat ground truth);\n"
               "                 --tol is then only checked if given explicitly\n"
               "  --heatmap P    write a PNG of per-pixel max channel error, log scale 1e-6..1\n"
               "  --worst K      list the K tiles (16x16) with the highest mean abs error\n"
               "exit: 0 pass, 1 fail, 2 usage or input error\n");
}

[[noreturn]] void bad(const std::string& msg) {
  std::fprintf(stderr, "check: %s\n", msg.c_str());
  usage(stderr);
  std::exit(2);
}

double to_double(const std::string& flag, const char* s) {
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (*s == '\0' || *end != '\0' || !std::isfinite(v)) bad(flag + ": not a number '" + s + "'");
  return v;
}

Args parse(int argc, char** argv) {
  Args a;
  std::vector<std::string> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) bad(f + " needs a value");
      return argv[++i];
    };
    if (f == "--help" || f == "-h") { usage(stdout); std::exit(0); }
    else if (f == "--tol") {
      a.tol = to_double(f, next());
      if (a.tol < 0) bad("--tol must be >= 0");
      a.tol_given = true;
    } else if (f == "--min-psnr") {
      a.min_psnr = to_double(f, next());
      a.psnr_given = true;
    } else if (f == "--heatmap") {
      a.heatmap = next();
    } else if (f == "--worst") {
      const char* s = next();
      auto [p, ec] = std::from_chars(s, s + std::strlen(s), a.worst);
      if (ec != std::errc{} || *p != '\0' || a.worst < 0) bad("--worst: not a count '" + std::string(s) + "'");
    } else if (f.size() > 1 && f[0] == '-') {
      bad("unknown flag " + f);
    } else {
      pos.push_back(f);
    }
  }
  if (pos.size() != 2) bad("need exactly two images");
  a.a = pos[0];
  a.b = pos[1];
  return a;
}

// Loads by extension. Returns a short description of the format for the report.
Image load(const std::filesystem::path& p, std::string& format) {
  const std::string ext = p.extension().string();
  if (ext == ".npy") {
    std::string layout;
    Image img = splat::read_npy(p, &layout);
    format = "npy " + layout;
    return img;
  }
  if (ext == ".pfm") {
    format = "pfm";
    return splat::read_pfm(p);
  }
  throw std::runtime_error(p.string() + ": unknown extension '" + ext + "' (need .pfm or .npy)");
}

std::uint32_t bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

double clamp01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

// PSNR over finite pairs, both clamped to [0,1] (as 3DGS evaluation does). `b_index` maps
// a value index in A to the index of the value in B it is compared with, so the same code
// computes the plain, flipped and channel-swapped scores.
template <class Map>
double psnr(const Image& A, const Image& B, Map b_index) {
  double se = 0;
  std::size_t n = 0;
  for (std::size_t i = 0; i < A.rgb.size(); ++i) {
    const float a = A.rgb[i], b = B.rgb[b_index(i)];
    if (!std::isfinite(a) || !std::isfinite(b)) continue;
    const double d = clamp01(a) - clamp01(b);
    se += d * d;
    ++n;
  }
  if (n == 0) return std::numeric_limits<double>::quiet_NaN();
  const double mse = se / static_cast<double>(n);
  return mse == 0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10(1.0 / mse);
}

void print_db(const char* key, double v) {
  if (std::isinf(v)) std::printf("%s,inf\n", key);
  else if (std::isnan(v)) std::printf("%s,nan\n", key);
  else std::printf("%s,%.3f\n", key, v);
}

// Heatmap colours for pixels that differ: blue (error <= 1e-6), purple, red, yellow, white
// (error >= 1). Never black, so even a 1-ulp difference is visible. Black = bit-identical,
// magenta = non-finite.
void heat_color(double t, float* rgb) {
  static const float stops[5][3] = {{0.2f, 0.3f, 1}, {0.6f, 0.1f, 0.7f}, {0.85f, 0.1f, 0.1f}, {1, 0.85f, 0}, {1, 1, 1}};
  t = clamp01(t) * 4;
  const int k = std::min(3, static_cast<int>(t));
  const double u = t - k;
  for (int c = 0; c < 3; ++c) rgb[c] = static_cast<float>(stops[k][c] + u * (stops[k + 1][c] - stops[k][c]));
}

}  // namespace

int main(int argc, char** argv) try {
  const Args args = parse(argc, argv);

  std::string fa, fb;
  const Image A = load(args.a, fa);
  const Image B = load(args.b, fb);
  std::printf("a,%s,%s,%dx%d\n", args.a.string().c_str(), fa.c_str(), A.width, A.height);
  std::printf("b,%s,%s,%dx%d\n", args.b.string().c_str(), fb.c_str(), B.width, B.height);
  if (A.width != B.width || A.height != B.height) {
    std::fprintf(stderr, "check: size mismatch: A is %dx%d, B is %dx%d\n", A.width, A.height, B.width, B.height);
    return 2;
  }
  const int W = A.width, H = A.height;
  const std::size_t n = A.rgb.size();

  // Per-value pass: exact matches, non-finite counts, errors (unclamped).
  std::size_t nonfinite_a = 0, nonfinite_b = 0, identical = 0, finite_pairs = 0;
  double max_abs = -1, sum_abs = 0, sum_sq = 0;
  std::size_t max_at = 0, first_diff = n;
  std::vector<float> pix_err(static_cast<std::size_t>(W) * H, 0.f);  // max channel |d|, NaN if non-finite
  std::vector<char> pix_differs(pix_err.size(), 0);  // any channel not bit-identical
  std::vector<char> pix_over(pix_err.size(), 0);     // any channel outside tol (tol 0: not bit-identical)
  for (std::size_t i = 0; i < n; ++i) {
    const float a = A.rgb[i], b = B.rgb[i];
    const bool same = bits(a) == bits(b);
    identical += same;
    if (!same) {
      pix_differs[i / 3] = 1;
      if (first_diff == n) first_diff = i;
      if (args.tol == 0) pix_over[i / 3] = 1;
    }
    const bool fa_ok = std::isfinite(a), fb_ok = std::isfinite(b);
    nonfinite_a += !fa_ok;
    nonfinite_b += !fb_ok;
    float& pe = pix_err[i / 3];
    if (!fa_ok || !fb_ok) {
      pe = std::numeric_limits<float>::quiet_NaN();
      pix_over[i / 3] = 1;
      continue;
    }
    const double d = std::fabs(static_cast<double>(a) - static_cast<double>(b));
    if (d > args.tol) pix_over[i / 3] = 1;
    ++finite_pairs;
    sum_abs += d;
    sum_sq += d * d;
    if (d > max_abs) { max_abs = d; max_at = i; }
    if (!std::isnan(pe)) pe = std::max(pe, static_cast<float>(d));
  }
  std::size_t mismatched = 0;
  for (char o : pix_over) mismatched += o;

  std::printf("nonfinite_a,%zu\n", nonfinite_a);
  std::printf("nonfinite_b,%zu\n", nonfinite_b);
  std::printf("identical_values,%zu of %zu\n", identical, n);
  std::printf("identical,%s\n", identical == n ? "yes" : "no");
  if (first_diff < n)
    std::printf("first_diff_at,x=%zu y=%zu c=%zu a=%.9g b=%.9g\n", first_diff / 3 % W, first_diff / 3 / W,
                first_diff % 3, A.rgb[first_diff], B.rgb[first_diff]);
  if (finite_pairs > 0) {
    const std::size_t px = max_at / 3;
    std::printf("max_abs,%.9g\n", max_abs);
    std::printf("max_abs_at,x=%zu y=%zu c=%zu a=%.9g b=%.9g\n", px % W, px / W, max_at % 3,
                A.rgb[max_at], B.rgb[max_at]);
    std::printf("mean_abs,%.9g\n", sum_abs / finite_pairs);
    std::printf("rmse,%.9g\n", std::sqrt(sum_sq / finite_pairs));
  }
  const double p = psnr(A, B, [](std::size_t i) { return i; });
  print_db("psnr", p);
  std::printf("mismatched_pixels,%zu of %zu (%.4f%%),tol=%g\n", mismatched, pix_err.size(),
              100.0 * mismatched / pix_err.size(), args.tol);

  // Orientation checks: if B scores much better flipped or with R and B swapped, it was
  // probably saved that way (wrong row order, or BGR from OpenCV).
  const double MUCH_BETTER_DB = 3.0;
  if (!std::isinf(p) && !std::isnan(p)) {
    const std::size_t row = static_cast<std::size_t>(W) * 3;
    const double p_flip = psnr(A, B, [&](std::size_t i) {
      const std::size_t y = i / row;
      return (H - 1 - y) * row + i % row;
    });
    const double p_bgr = psnr(A, B, [](std::size_t i) { return i - i % 3 + (2 - i % 3); });
    print_db("psnr_if_b_flipped", p_flip);
    print_db("psnr_if_b_bgr", p_bgr);
    if (p_flip > p + MUCH_BETTER_DB)
      std::printf("warning,B looks upside down (PSNR %.2f dB flipped vs %.2f dB as is); check the row order\n", p_flip, p);
    if (p_bgr > p + MUCH_BETTER_DB)
      std::printf("warning,B looks like BGR (PSNR %.2f dB with R and B swapped vs %.2f dB as is)\n", p_bgr, p);
  }

  // Worst tiles, ranked by mean abs error (max alone mostly ranks single edge pixels).
  if (args.worst > 0) {
    const int tx_n = (W + splat::TILE - 1) / splat::TILE, ty_n = (H + splat::TILE - 1) / splat::TILE;
    struct TileErr { int t; double mean, max; std::size_t nonfinite; };
    std::vector<TileErr> tiles;
    tiles.reserve(static_cast<std::size_t>(tx_n) * ty_n);
    for (int ty = 0; ty < ty_n; ++ty)
      for (int tx = 0; tx < tx_n; ++tx) {
        double s = 0, mx = 0;
        std::size_t cnt = 0, bad_px = 0;
        for (int y = ty * splat::TILE; y < std::min(H, (ty + 1) * splat::TILE); ++y)
          for (int x = tx * splat::TILE; x < std::min(W, (tx + 1) * splat::TILE); ++x)
            for (int c = 0; c < 3; ++c) {
              const std::size_t i = (static_cast<std::size_t>(y) * W + x) * 3 + c;
              const float a = A.rgb[i], b = B.rgb[i];
              if (!std::isfinite(a) || !std::isfinite(b)) { ++bad_px; continue; }
              const double d = std::fabs(static_cast<double>(a) - b);
              s += d;
              mx = std::max(mx, d);
              ++cnt;
            }
        tiles.push_back({ty * tx_n + tx, cnt ? s / cnt : 0, mx, bad_px});
      }
    const std::size_t k = std::min<std::size_t>(args.worst, tiles.size());
    std::partial_sort(tiles.begin(), tiles.begin() + k, tiles.end(), [](const TileErr& x, const TileErr& y) {
      if (x.nonfinite != y.nonfinite) return x.nonfinite > y.nonfinite;
      return x.mean != y.mean ? x.mean > y.mean : x.t < y.t;
    });
    std::printf("worst_tiles,rank,tile,tx,ty,x0,y0,mean_abs,max_abs,nonfinite\n");
    for (std::size_t r = 0; r < k; ++r) {
      const TileErr& e = tiles[r];
      const int tx = e.t % tx_n, ty = e.t / tx_n;
      std::printf("worst_tile,%zu,%d,%d,%d,%d,%d,%.6g,%.6g,%zu\n", r + 1, e.t, tx, ty, tx * splat::TILE,
                  ty * splat::TILE, e.mean, e.max, e.nonfinite);
    }
  }

  if (!args.heatmap.empty()) {
    Image hm(W, H);
    for (std::size_t i = 0; i < pix_err.size(); ++i) {
      const float e = pix_err[i];
      float* rgb = &hm.rgb[i * 3];
      if (std::isnan(e)) { rgb[0] = 1; rgb[1] = 0; rgb[2] = 1; continue; }
      if (!pix_differs[i]) continue;  // bit-identical stays black
      heat_color(e > 0 ? (std::log10(static_cast<double>(e)) + 6.0) / 6.0 : 0.0, rgb);  // 1e-6 -> 0, 1 -> 1
    }
    if (args.heatmap.has_parent_path()) std::filesystem::create_directories(args.heatmap.parent_path());
    splat::write_png(args.heatmap, hm);
    std::printf("heatmap,%s,log10 scale 1e-6 (blue) to 1 (white); bit-identical black, non-finite magenta\n",
                args.heatmap.string().c_str());
  }

  // Verdict.
  const bool finite_ok = nonfinite_a == 0 && nonfinite_b == 0;
  const bool check_tol = args.tol_given || !args.psnr_given;
  // tol 0 is bitwise: -0 vs +0 fails, since it means the operations ran in a different order.
  const bool within_tol = args.tol == 0 ? identical == n : finite_pairs > 0 && max_abs <= args.tol;
  const bool tol_ok = !check_tol || within_tol;
  const bool psnr_ok = !args.psnr_given || (!std::isnan(p) && p >= args.min_psnr);
  std::string why;
  if (!finite_ok) why += " non-finite values;";
  if (!tol_ok) why += args.tol == 0 ? " not bit-identical;" : " max_abs > tol;";
  if (!psnr_ok) why += " psnr < min-psnr;";
  if (args.psnr_given) std::printf("mode,psnr >= %g%s\n", args.min_psnr, check_tol ? " and tol" : "");
  else std::printf("mode,tol %g\n", args.tol);
  const bool pass = finite_ok && tol_ok && psnr_ok;
  std::printf("result,%s%s\n", pass ? "PASS" : "FAIL", why.c_str());
  return pass ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "check: %s\n", e.what());
  return 2;
}
