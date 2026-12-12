// render_orbit: renders a 360-degree orbit around the scene, one PNG per frame, with the same
// ParlayLib pipeline as render_par (par/render.cpp). Frames are rendered one at a time, each
// using all PARLAY_NUM_THREADS workers.
//
// The orbit is fitted to the training cameras in cameras.json:
//   target  least-squares point closest to every camera's viewing ray
//   up      normalized mean of the cameras' up vectors (-y camera axis, COLMAP convention)
//   path    for each orbit angle, the median radius and height of the cameras whose angle around
//           the up axis is within +-15 degrees, so the path follows where the photos were taken.
// Angles are measured from the reference camera (--camera, default 0), so frame 0 sits near it.
// The intrinsics are the reference camera's, scaled to --width (default 980).
//
// stdout: CSV "frame,visible,records,max_tile_records,ms", also written to --csv.
// stderr: the fitted orbit and progress.
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/sequence.h>

#include "par/render.hpp"
#include "splat/camera.hpp"
#include "splat/cli.hpp"
#include "splat/image_io.hpp"
#include "splat/ply.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kWindowDeg = 15.0;  // half-width of the per-angle camera window
constexpr int kMaxFrames = 1000;     // frame_%03d.png

using V3 = std::array<double, 3>;
V3 operator+(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 operator-(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 operator*(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double norm(const V3& a) { return std::sqrt(dot(a, a)); }
V3 normalize(const V3& a) {
  const double n = norm(a);
  if (!(n > 1e-12)) throw std::runtime_error("orbit fit: cannot normalize a zero vector");
  return (1.0 / n) * a;
}
double deg(double rad) { return rad * 180.0 / kPi; }
double angle_between(const V3& a, const V3& b) {
  return deg(std::acos(std::clamp(dot(normalize(a), normalize(b)), -1.0, 1.0)));
}

// Camera axes in world space. R_w2c rows are the camera's x (right), y (down), z (forward).
V3 cam_row(const splat::Camera& c, int r) { return {c.R_w2c[r * 3 + 0], c.R_w2c[r * 3 + 1], c.R_w2c[r * 3 + 2]}; }
V3 cam_center(const splat::Camera& c) { return {c.center[0], c.center[1], c.center[2]}; }

// Solves A x = b for a symmetric 3x3 A (Cramer's rule, in double).
V3 solve3(const double A[3][3], const V3& b) {
  auto det3 = [](const double M[3][3]) {
    return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
           M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  };
  const double d = det3(A);
  if (!(std::abs(d) > 1e-9)) throw std::runtime_error("orbit fit: camera rays are (nearly) parallel");
  V3 x{};
  for (int k = 0; k < 3; ++k) {
    double M[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) M[i][j] = j == k ? b[i] : A[i][j];
    x[k] = det3(M) / d;
  }
  return x;
}

double median(std::vector<double> v) {
  const std::size_t h = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + h, v.end());
  if (v.size() % 2) return v[h];
  return 0.5 * (v[h] + *std::max_element(v.begin(), v.begin() + h));
}

struct Orbit {
  V3 target, up, e1, e2;           // e1, e2: orthonormal basis of the plane perpendicular to up
  std::vector<double> ang, rad, h;  // per training camera: angle (rad), radius, height
};

Orbit fit_orbit(const std::vector<splat::Camera>& cams, int ref) {
  Orbit o;
  // target: minimize sum_i |(I - f_i f_i^T)(p - c_i)|^2  =>  sum (I - f f^T) p = sum (I - f f^T) c.
  double A[3][3] = {};
  V3 b{}, up_sum{};
  for (const auto& c : cams) {
    const V3 f = normalize(cam_row(c, 2)), p = cam_center(c);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        const double P = (i == j ? 1.0 : 0.0) - f[i] * f[j];
        A[i][j] += P;
        b[i] += P * p[j];
      }
    up_sum = up_sum + (-1.0) * cam_row(c, 1);
  }
  o.target = solve3(A, b);
  o.up = normalize(up_sum);

  // Angle 0 = the reference camera's direction from the target, in the plane perpendicular to up.
  auto radial = [&](const V3& p) {
    const V3 d = p - o.target;
    return d - dot(d, o.up) * o.up;
  };
  o.e1 = normalize(radial(cam_center(cams[static_cast<std::size_t>(ref)])));
  o.e2 = cross(o.up, o.e1);  // right-handed about up
  for (const auto& c : cams) {
    const V3 d = cam_center(c) - o.target, r = radial(cam_center(c));
    o.ang.push_back(std::atan2(dot(r, o.e2), dot(r, o.e1)));
    o.rad.push_back(norm(r));
    o.h.push_back(dot(d, o.up));
  }
  return o;
}

// Median radius and height of the cameras within +-kWindowDeg of theta. If none are, the
// window grows by kWindowDeg until some are. `used` gets the count and the final half-width.
void path_at(const Orbit& o, double theta, double& radius, double& height, int& used, double& half_deg) {
  for (half_deg = kWindowDeg;; half_deg += kWindowDeg) {
    std::vector<double> r, h;
    for (std::size_t i = 0; i < o.ang.size(); ++i)
      if (std::abs(std::remainder(o.ang[i] - theta, 2 * kPi)) <= half_deg * kPi / 180.0) {
        r.push_back(o.rad[i]);
        h.push_back(o.h[i]);
      }
    if (!r.empty()) {
      radius = median(r);
      height = median(h);
      used = static_cast<int>(r.size());
      return;
    }
  }
}

// A camera at `pos` looking at `target`, with the image's up as close to `up` as possible.
// COLMAP axes: x right, y down, z forward. right = forward x up, down = forward x right.
splat::Camera look_at(const splat::Camera& intrinsics, const V3& pos, const V3& target, const V3& up, int index) {
  const V3 z = normalize(target - pos);
  const V3 x = normalize(cross(z, up));
  const V3 y = cross(z, x);
  splat::Camera c;
  c.index = index;
  char name[32];
  std::snprintf(name, sizeof name, "orbit_%03d", index);
  c.name = name;
  c.width = intrinsics.width;
  c.height = intrinsics.height;
  c.fx = intrinsics.fx;
  c.fy = intrinsics.fy;
  const V3 rows[3] = {x, y, z};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) c.R_w2c[i * 3 + j] = static_cast<float>(rows[i][j]);
    c.t_w2c[i] = static_cast<float>(-dot(rows[i], pos));
    c.center[i] = static_cast<float>(pos[i]);
  }
  return c;
}

void orbit_usage() {
  std::fprintf(stderr,
               "render_orbit extra flags:\n"
               "  --frames N       number of frames around the orbit, default 360, at most %d\n"
               "  --out-dir DIR    writes DIR/frame_000.png ..., default out/orbit\n"
               "  --csv FILE       per-frame CSV, default results/orbit_<scene>.csv\n"
               "  --camera K       reference camera: intrinsics and the orbit's angle 0, default 0\n"
               "  --width W        default 980 (when neither --width nor --height is given)\n"
               "  --out is ignored. Common flags:\n",
               kMaxFrames);
}

}  // namespace

int main(int argc, char** argv) try {
  // Take out render_orbit's own flags, pass the rest to the shared parser.
  int frames = 360;
  std::filesystem::path out_dir = "out/orbit", csv_path;
  std::vector<char*> rest{argv[0]};
  for (int a = 1; a < argc; ++a) {
    const std::string_view arg = argv[a];
    auto value = [&]() -> const char* {
      if (a + 1 >= argc) {
        std::fprintf(stderr, "render_orbit: %s needs a value\n", argv[a]);
        std::exit(2);
      }
      return argv[++a];
    };
    if (arg == "--help" || arg == "-h") {
      orbit_usage();
      rest.push_back(argv[a]);
    } else if (arg == "--frames") {
      const char* s = value();
      char* end = nullptr;
      errno = 0;
      const long n = std::strtol(s, &end, 10);
      if (*s == '\0' || *end != '\0' || errno || n < 1 || n > kMaxFrames) {
        std::fprintf(stderr, "render_orbit: --frames expects an integer in [1, %d], got '%s'\n", kMaxFrames, s);
        return 2;
      }
      frames = static_cast<int>(n);
    } else if (arg == "--out-dir") {
      out_dir = value();
    } else if (arg == "--csv") {
      csv_path = value();
    } else {
      rest.push_back(argv[a]);
    }
  }
  splat::Options opt = splat::parse_options(static_cast<int>(rest.size()), rest.data(), "render_orbit");
  if (opt.cameras.empty()) {
    std::fprintf(stderr, "render_orbit: no cameras file; pass --scene DIR or --cameras FILE\n");
    return 2;
  }
  if (opt.width == 0 && opt.height == 0) opt.width = 980;
  if (csv_path.empty()) {
    std::string scene = opt.cameras.parent_path().filename().string();
    if (scene.empty()) scene = "scene";
    csv_path = std::filesystem::path("results") / ("orbit_" + scene + ".csv");
  }

  const std::vector<splat::Camera> cams = splat::load_cameras(opt.cameras, opt.width, opt.height);
  if (opt.camera >= static_cast<int>(cams.size()))
    throw std::runtime_error("--camera " + std::to_string(opt.camera) + " out of range (file has " +
                             std::to_string(cams.size()) + " cameras)");
  const splat::Camera& ref = cams[static_cast<std::size_t>(opt.camera)];

  // --- Fit the orbit and report it. ---
  const Orbit o = fit_orbit(cams, opt.camera);
  std::fprintf(stderr, "orbit fit from %zu cameras\n", cams.size());
  std::fprintf(stderr, "  target (%.4f, %.4f, %.4f)\n", o.target[0], o.target[1], o.target[2]);
  std::fprintf(stderr, "  up     (%.4f, %.4f, %.4f)\n", o.up[0], o.up[1], o.up[2]);
  {
    double spread = 0, miss = 0;
    for (const auto& c : cams) spread = std::max(spread, angle_between(-1.0 * cam_row(c, 1), o.up));
    for (const auto& c : cams) {  // distance from the target to each viewing ray
      const V3 f = normalize(cam_row(c, 2)), d = o.target - cam_center(c);
      miss += norm(d - dot(d, f) * f);
    }
    std::fprintf(stderr, "  largest camera-up deviation from the fitted up: %.1f deg\n", spread);
    std::fprintf(stderr, "  mean distance from the target to a camera ray: %.3f\n", miss / cams.size());
    const auto [amin, amax] = std::minmax_element(o.rad.begin(), o.rad.end());
    const auto [hmin, hmax] = std::minmax_element(o.h.begin(), o.h.end());
    std::fprintf(stderr, "  camera radius %.3f..%.3f, height %.3f..%.3f\n", *amin, *amax, *hmin, *hmax);
  }

  // --- One camera per frame. ---
  const auto path = parlay::tabulate(static_cast<std::size_t>(frames), [&](std::size_t k) {
    const double theta = 2 * kPi * static_cast<double>(k) / frames;
    double radius = 0, height = 0, half = 0;
    int used = 0;
    path_at(o, theta, radius, height, used, half);
    const V3 pos = o.target + radius * (std::cos(theta) * o.e1 + std::sin(theta) * o.e2) + height * o.up;
    return std::make_pair(look_at(ref, pos, o.target, o.up, static_cast<int>(k)), std::array<double, 4>{radius, height, double(used), half});
  });
  {
    double rmin = 1e300, rmax = 0, hmin = 1e300, hmax = -1e300, wmax = 0;
    int umin = 1 << 30;
    for (const auto& [c, info] : path) {
      rmin = std::min(rmin, info[0]), rmax = std::max(rmax, info[0]);
      hmin = std::min(hmin, info[1]), hmax = std::max(hmax, info[1]);
      umin = std::min(umin, static_cast<int>(info[2])), wmax = std::max(wmax, info[3]);
    }
    std::fprintf(stderr, "  path radius %.3f..%.3f, height %.3f..%.3f, min cameras per window %d, widest window +-%.0f deg\n",
                 rmin, rmax, hmin, hmax, umin, wmax);
    const splat::Camera& f0 = path[0].first;
    std::fprintf(stderr,
                 "  frame 0 vs camera %d: center %.3f apart, right axis %.1f deg, down axis %.1f deg, "
                 "forward %.1f deg\n",
                 ref.index, norm(cam_center(f0) - cam_center(ref)), angle_between(cam_row(f0, 0), cam_row(ref, 0)),
                 angle_between(cam_row(f0, 1), cam_row(ref, 1)), angle_between(cam_row(f0, 2), cam_row(ref, 2)));
  }
  std::fprintf(stderr, "frames %d at %dx%d (fx %.2f fy %.2f from camera %d)\n", frames, ref.width, ref.height, ref.fx,
               ref.fy, ref.index);

  // --- Load and render. ---
  auto t0 = std::chrono::steady_clock::now();
  const splat::Gaussians g = splat::load_ply(opt.ply);
  std::fprintf(stderr, "loaded %s (%zu Gaussians) in %.1f ms\n", opt.ply.string().c_str(), g.n,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  std::fprintf(stderr, "workers %zu\n", static_cast<std::size_t>(parlay::num_workers()));

  std::filesystem::create_directories(out_dir);
  if (csv_path.has_parent_path()) std::filesystem::create_directories(csv_path.parent_path());
  std::FILE* csv = std::fopen(csv_path.string().c_str(), "w");
  if (!csv) throw std::runtime_error("cannot open " + csv_path.string() + ": " + std::strerror(errno));
  const char* header = "frame,visible,records,max_tile_records,ms\n";
  std::fputs(header, stdout);
  std::fputs(header, csv);

  std::size_t nonfinite = 0;
  for (int k = 0; k < frames; ++k) {
    splat::par::RenderStats st;
    const splat::Image img = splat::par::render(g, path[static_cast<std::size_t>(k)].first, opt.bg, &st, false);
    for (float x : img.rgb) nonfinite += !std::isfinite(x);
    char name[32];
    std::snprintf(name, sizeof name, "frame_%03d.png", k);
    splat::write_png(out_dir / name, img);
    for (std::FILE* f : {stdout, csv})
      std::fprintf(f, "%d,%zu,%zu,%zu,%.3f\n", k, st.visible, st.records, st.max_tile_records, st.ms);
    std::fflush(stdout);
  }
  std::fclose(csv);
  std::fprintf(stderr, "wrote %d frames to %s, CSV to %s, non-finite values: %zu\n", frames, out_dir.string().c_str(),
               csv_path.string().c_str(), nonfinite);
  return nonfinite == 0 ? 0 : 3;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
