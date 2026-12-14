// render_orbit: renders many frames with the same ParlayLib pipeline as render_par
// (par/render.cpp), one PNG per frame.
//
// --path orbit (default): a 360-degree orbit fitted to the training cameras in cameras.json:
//   target  least-squares point closest to every camera's viewing ray
//   up      normalized mean of the cameras' up vectors (-y camera axis, COLMAP convention)
//   path    for each orbit angle, the median radius and height of the cameras whose angle around
//           the up axis is within +-15 degrees, so the path follows where the photos were taken.
// Angles are measured from the reference camera (--camera, default 0), so frame 0 sits near it.
// The intrinsics are the reference camera's, scaled to --width (default 980).
// --path train: the training cameras themselves, at native resolution unless --width/--height.
//
// --batch K renders K frames at a time: a parlay::parallel_for over the K frames (granularity 1),
// each calling the already-parallel render() (nested fork-join). K = 1 is one frame at a time
// with all workers. The images do not depend on K.
//
// Each frame's task writes its own PNG right after rendering it, so writes run in parallel and
// overlap with rendering (--no-write: render only).
//
// stdout: CSV "frame,visible,records,max_tile_records,ms" (also written to --csv), then one
// "summary ..." line; its wall_s is render + write. The CSV ms is render only, and with K > 1 it
// is a frame's own wall time while it shares the workers.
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
// rows_out (if non-null) gets the world-to-camera rows in double, for --dump-cameras.
splat::Camera look_at(const splat::Camera& intrinsics, const V3& pos, const V3& target, const V3& up, int index,
                      std::array<V3, 3>* rows_out = nullptr) {
  const V3 z = normalize(target - pos);
  const V3 x = normalize(cross(z, up));
  const V3 y = cross(z, x);
  if (rows_out) *rows_out = {x, y, z};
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

// One frame of the orbit: the camera plus what --dump-cameras and the fit report need.
struct OrbitFrame {
  splat::Camera cam;
  std::array<V3, 3> rows;           // world-to-camera rows (= camera-to-world columns), double
  V3 pos;                           // camera center, double
  double radius, height, half_deg;  // path_at results
  int used;
};

// Writes the orbit cameras as a 3DGS cameras.json, so render_seq --cameras FILE --camera K
// renders frame K. Doubles are printed with 17 significant digits (exact round trip), and
// load_camera rebuilds exactly the same float camera: same R and center roundings, and its
// translation sum rounds the same way as -dot(rows[i], pos) in look_at.
void dump_cameras(const std::filesystem::path& file, const parlay::sequence<OrbitFrame>& frames) {
  if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
  std::FILE* f = std::fopen(file.string().c_str(), "w");
  if (!f) throw std::runtime_error("cannot open " + file.string() + ": " + std::strerror(errno));
  std::fputs("[\n", f);
  for (std::size_t k = 0; k < frames.size(); ++k) {
    const OrbitFrame& o = frames[k];
    // rotation in cameras.json is camera-to-world, given as rows: row i = (x_i, y_i, z_i).
    std::fprintf(f, "  {\"id\": %zu, \"img_name\": \"%s\", \"width\": %d, \"height\": %d, ", k, o.cam.name.c_str(),
                 o.cam.width, o.cam.height);
    std::fprintf(f, "\"position\": [%.17g, %.17g, %.17g], \"rotation\": [", o.pos[0], o.pos[1], o.pos[2]);
    for (int i = 0; i < 3; ++i)
      std::fprintf(f, "%s[%.17g, %.17g, %.17g]", i ? ", " : "", o.rows[0][i], o.rows[1][i], o.rows[2][i]);
    std::fprintf(f, "], \"fy\": %.17g, \"fx\": %.17g}%s\n", static_cast<double>(o.cam.fy),
                 static_cast<double>(o.cam.fx), k + 1 < frames.size() ? "," : "");
  }
  std::fputs("]\n", f);
  if (std::fclose(f) != 0) throw std::runtime_error("error writing " + file.string());
}

void orbit_usage() {
  std::fprintf(stderr,
               "render_orbit extra flags:\n"
               "  --path orbit|train  orbit (default): fitted 360-degree orbit; train: the cameras in\n"
               "                   cameras.json, at native resolution unless --width/--height\n"
               "  --frames N       orbit: number of frames, default 360; train: first N cameras,\n"
               "                   default all. At most %d\n"
               "  --batch K        frames rendered at once (nested parallel_for), default 1\n"
               "  --variant a|b    stage-4 sort, default a (see par/render.hpp)\n"
               "  --out-dir DIR    image folder, default out/orbit or out/train\n"
               "  --no-write       render only, write no images\n"
               "  --pfm            also write a .pfm per frame (for check)\n"
               "  --csv FILE       per-frame CSV, default results/<path>_<scene>.csv\n"
               "  --dump-cameras FILE  orbit only: write the orbit cameras as cameras.json, then exit\n"
               "  --camera K       orbit: reference camera (intrinsics, angle 0), default 0\n"
               "  --width W        orbit: default 980 (when neither --width nor --height is given)\n"
               "  --out is ignored. Common flags:\n",
               kMaxFrames);
}

int parse_int(const char* flag, const char* s, int lo, int hi) {
  char* end = nullptr;
  errno = 0;
  const long n = std::strtol(s, &end, 10);
  if (*s == '\0' || *end != '\0' || errno || n < lo || n > hi) {
    std::fprintf(stderr, "render_orbit: %s expects an integer in [%d, %d], got '%s'\n", flag, lo, hi, s);
    std::exit(2);
  }
  return static_cast<int>(n);
}

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) try {
  const auto t_start = std::chrono::steady_clock::now();
  // Take out render_orbit's own flags, pass the rest to the shared parser.
  int frames = 0;  // 0 = default (orbit 360, train all)
  int batch = 1;
  bool train = false, no_write = false, pfm = false;
  splat::par::SortVariant variant = splat::par::SortVariant::A;
  std::filesystem::path out_dir, csv_path, dump_path;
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
      frames = parse_int("--frames", value(), 1, kMaxFrames);
    } else if (arg == "--batch") {
      batch = parse_int("--batch", value(), 1, kMaxFrames);
    } else if (arg == "--path") {
      const std::string_view v = value();
      if (v != "orbit" && v != "train") {
        std::fprintf(stderr, "render_orbit: --path expects orbit or train\n");
        return 2;
      }
      train = v == "train";
    } else if (arg == "--variant") {
      const std::string_view v = value();
      if (v != "a" && v != "b") {
        std::fprintf(stderr, "render_orbit: --variant expects a or b\n");
        return 2;
      }
      variant = v == "a" ? splat::par::SortVariant::A : splat::par::SortVariant::B;
    } else if (arg == "--out-dir") {
      out_dir = value();
    } else if (arg == "--csv") {
      csv_path = value();
    } else if (arg == "--dump-cameras") {
      dump_path = value();
    } else if (arg == "--no-write") {
      no_write = true;
    } else if (arg == "--pfm") {
      pfm = true;
    } else {
      rest.push_back(argv[a]);
    }
  }
  splat::Options opt = splat::parse_options(static_cast<int>(rest.size()), rest.data(), "render_orbit");
  if (opt.cameras.empty()) {
    std::fprintf(stderr, "render_orbit: no cameras file; pass --scene DIR or --cameras FILE\n");
    return 2;
  }
  if (train && !dump_path.empty()) {
    std::fprintf(stderr, "render_orbit: --dump-cameras is for --path orbit (train cameras are already a file)\n");
    return 2;
  }
  if (no_write && pfm) {
    std::fprintf(stderr, "render_orbit: --pfm and --no-write together make no sense\n");
    return 2;
  }
  const char* path_name = train ? "train" : "orbit";
  if (!train && opt.width == 0 && opt.height == 0) opt.width = 980;
  if (out_dir.empty()) out_dir = std::filesystem::path("out") / path_name;
  if (csv_path.empty()) {
    std::string scene = opt.cameras.parent_path().filename().string();
    if (scene.empty()) scene = "scene";
    csv_path = std::filesystem::path("results") / (std::string(path_name) + "_" + scene + ".csv");
  }

  const std::vector<splat::Camera> cams = splat::load_cameras(opt.cameras, opt.width, opt.height);
  if (opt.camera >= static_cast<int>(cams.size()))
    throw std::runtime_error("--camera " + std::to_string(opt.camera) + " out of range (file has " +
                             std::to_string(cams.size()) + " cameras)");

  // --- The cameras to render. ---
  std::vector<splat::Camera> views;
  const char* name_fmt = "frame_%03d";
  if (train) {
    const int n = frames ? std::min<int>(frames, static_cast<int>(cams.size())) : static_cast<int>(cams.size());
    if (n > kMaxFrames) throw std::runtime_error("more than " + std::to_string(kMaxFrames) + " cameras");
    views.assign(cams.begin(), cams.begin() + n);
    name_fmt = "cam_%03d";
    std::fprintf(stderr, "training cameras: %d of %zu\n", n, cams.size());
  } else {
    if (!frames) frames = 360;
    const splat::Camera& ref = cams[static_cast<std::size_t>(opt.camera)];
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

    // One camera per frame.
    const auto path = parlay::tabulate(static_cast<std::size_t>(frames), [&](std::size_t k) {
      const double theta = 2 * kPi * static_cast<double>(k) / frames;
      OrbitFrame f{};
      path_at(o, theta, f.radius, f.height, f.used, f.half_deg);
      f.pos = o.target + f.radius * (std::cos(theta) * o.e1 + std::sin(theta) * o.e2) + f.height * o.up;
      f.cam = look_at(ref, f.pos, o.target, o.up, static_cast<int>(k), &f.rows);
      return f;
    });
    {
      double rmin = 1e300, rmax = 0, hmin = 1e300, hmax = -1e300, wmax = 0;
      int umin = 1 << 30;
      for (const auto& f : path) {
        rmin = std::min(rmin, f.radius), rmax = std::max(rmax, f.radius);
        hmin = std::min(hmin, f.height), hmax = std::max(hmax, f.height);
        umin = std::min(umin, f.used), wmax = std::max(wmax, f.half_deg);
      }
      std::fprintf(stderr, "  path radius %.3f..%.3f, height %.3f..%.3f, min cameras per window %d, widest window +-%.0f deg\n",
                   rmin, rmax, hmin, hmax, umin, wmax);
      const splat::Camera& f0 = path[0].cam;
      std::fprintf(stderr,
                   "  frame 0 vs camera %d: center %.3f apart, right axis %.1f deg, down axis %.1f deg, "
                   "forward %.1f deg\n",
                   ref.index, norm(cam_center(f0) - cam_center(ref)), angle_between(cam_row(f0, 0), cam_row(ref, 0)),
                   angle_between(cam_row(f0, 1), cam_row(ref, 1)), angle_between(cam_row(f0, 2), cam_row(ref, 2)));
    }
    std::fprintf(stderr, "frames %d at %dx%d (fx %.2f fy %.2f from camera %d)\n", frames, ref.width, ref.height,
                 ref.fx, ref.fy, ref.index);
    if (!dump_path.empty()) {
      dump_cameras(dump_path, path);
      std::fprintf(stderr, "wrote %d orbit cameras to %s\n", frames, dump_path.string().c_str());
      return 0;
    }
    for (const auto& f : path) views.push_back(f.cam);
  }
  const int n_frames = static_cast<int>(views.size());

  // --- Load and render. ---
  auto t0 = std::chrono::steady_clock::now();
  const splat::Gaussians g = splat::load_ply(opt.ply);
  std::fprintf(stderr, "loaded %s (%zu Gaussians) in %.1f ms\n", opt.ply.string().c_str(), g.n,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  std::fprintf(stderr, "workers %zu, batch %d, variant %c, %s\n", static_cast<std::size_t>(parlay::num_workers()),
               batch, variant == splat::par::SortVariant::A ? 'a' : 'b', no_write ? "no images written" : "writing images");

  if (!no_write) std::filesystem::create_directories(out_dir);
  if (csv_path.has_parent_path()) std::filesystem::create_directories(csv_path.parent_path());
  std::FILE* csv = std::fopen(csv_path.string().c_str(), "w");
  if (!csv) throw std::runtime_error("cannot open " + csv_path.string() + ": " + std::strerror(errno));
  const char* header = "frame,visible,records,max_tile_records,ms\n";
  std::fputs(header, stdout);
  std::fputs(header, csv);

  // Frames go in batches of `batch`. Inside a batch, frames run concurrently: the outer
  // parallel_for gives each frame its own task (granularity 1), and render() forks inside it.
  // Each task writes its own frame's files right after rendering it (different files, and
  // write_png/write_pfm keep no shared state), so writes overlap with the other frames'
  // rendering. wall_s covers render + write; the per-frame CSV ms is render only.
  struct Out {
    splat::Image img;
    splat::par::RenderStats st;
    std::string error;  // a failed write, reported after the batch (no exceptions out of tasks)
  };
  std::vector<Out> outs(static_cast<std::size_t>(std::min(batch, n_frames)));
  double wall_s = 0;
  std::size_t nonfinite = 0;
  for (int s = 0; s < n_frames; s += batch) {
    const int e = std::min(s + batch, n_frames);
    const auto tb = std::chrono::steady_clock::now();
    parlay::parallel_for(s, e, [&](std::size_t i) {
      Out& o = outs[i - s];
      o.img = splat::par::render(g, views[i], opt.bg, &o.st, false, variant);
      if (no_write) return;
      try {
        char name[32];
        std::snprintf(name, sizeof name, name_fmt, static_cast<int>(i));
        splat::write_png(out_dir / (std::string(name) + ".png"), o.img);
        if (pfm) splat::write_pfm(out_dir / (std::string(name) + ".pfm"), o.img);
      } catch (const std::exception& ex) {
        o.error = ex.what();
      }
    }, 1);
    wall_s += seconds_since(tb);
    for (int i = s; i < e; ++i) {
      Out& o = outs[static_cast<std::size_t>(i - s)];
      if (!o.error.empty()) throw std::runtime_error("frame " + std::to_string(i) + ": " + o.error);
      nonfinite += parlay::count_if(o.img.rgb, [](float x) { return !std::isfinite(x); });
      for (std::FILE* f : {stdout, csv})
        std::fprintf(f, "%d,%zu,%zu,%zu,%.3f\n", i, o.st.visible, o.st.records, o.st.max_tile_records, o.st.ms);
    }
    std::fflush(stdout);
  }
  std::fclose(csv);
  std::printf("summary path %s variant %c frames %d batch %d width %d height %d workers %zu writes %s wall_s %.3f "
              "fps %.3f end_to_end_s %.3f nonfinite %zu\n",
              path_name, variant == splat::par::SortVariant::A ? 'a' : 'b', n_frames, batch, views[0].width,
              views[0].height, static_cast<std::size_t>(parlay::num_workers()), no_write ? "no" : "yes", wall_s,
              n_frames / wall_s, seconds_since(t_start), nonfinite);
  std::fprintf(stderr, "%s %d frames to %s, CSV to %s, non-finite values: %zu\n", no_write ? "rendered" : "wrote",
               n_frames, no_write ? "(nowhere)" : out_dir.string().c_str(), csv_path.string().c_str(), nonfinite);
  return nonfinite == 0 ? 0 : 3;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
