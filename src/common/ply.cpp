#include "splat/ply.hpp"

#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splat {
namespace {

struct FileCloser {
  void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

[[noreturn]] void fail(const std::filesystem::path& p, const std::string& msg) {
  throw std::runtime_error("PLY " + p.string() + ": " + msg);
}

bool little_endian_host() {
  const std::uint32_t one = 1;
  unsigned char b;
  std::memcpy(&b, &one, 1);
  return b == 1;
}

// Reads one header line (without '\n' or '\r'). Returns nullopt at EOF.
std::optional<std::string> read_line(std::FILE* f) {
  std::string line;
  int c;
  while ((c = std::fgetc(f)) != EOF && c != '\n') line.push_back(static_cast<char>(c));
  if (c == EOF && line.empty()) return std::nullopt;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  return line;
}

std::vector<std::string_view> split(std::string_view s) {
  std::vector<std::string_view> out;
  std::size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && s[i] == ' ') ++i;
    std::size_t j = i;
    while (j < s.size() && s[j] != ' ') ++j;
    if (j > i) out.push_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}

struct Header {
  std::size_t n = 0;
  std::vector<std::string> props;  // float properties of 'vertex', in file order
};

Header parse_header(std::FILE* f, const std::filesystem::path& p) {
  auto first = read_line(f);
  if (!first || *first != "ply") fail(p, "not a .ply file (missing 'ply' magic)");

  Header h;
  bool in_vertex = false, saw_vertex = false, saw_format = false;
  while (true) {
    auto line = read_line(f);
    if (!line) fail(p, "unexpected end of file inside header");
    auto t = split(*line);
    if (t.empty() || t[0] == "comment" || t[0] == "obj_info") continue;
    if (t[0] == "end_header") break;
    if (t[0] == "format") {
      if (t.size() < 2 || t[1] != "binary_little_endian")
        fail(p, "only binary_little_endian is supported, got '" + *line + "'");
      saw_format = true;
    } else if (t[0] == "element") {
      if (t.size() != 3) fail(p, "bad element line '" + *line + "'");
      in_vertex = (t[1] == "vertex");
      if (in_vertex) {
        if (saw_vertex) fail(p, "duplicate 'element vertex'");
        saw_vertex = true;
        auto [ptr, ec] = std::from_chars(t[2].data(), t[2].data() + t[2].size(), h.n);
        if (ec != std::errc{} || ptr != t[2].data() + t[2].size()) fail(p, "bad vertex count");
      } else {
        fail(p, "unexpected element '" + std::string(t[1]) + "' (only 'vertex' supported)");
      }
    } else if (t[0] == "property") {
      if (!in_vertex) fail(p, "property outside 'element vertex'");
      if (t.size() != 3 || t[1] != "float")
        fail(p, "only 'property float <name>' is supported, got '" + *line + "'");
      h.props.emplace_back(t[2]);
    } else {
      fail(p, "unknown header line '" + *line + "'");
    }
  }
  if (!saw_format) fail(p, "missing format line");
  if (!saw_vertex) fail(p, "missing 'element vertex'");
  return h;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

std::filesystem::path scene_ply_path(const std::filesystem::path& scene_dir, int iteration) {
  return scene_dir / "point_cloud" / ("iteration_" + std::to_string(iteration)) / "point_cloud.ply";
}

Gaussians load_ply(const std::filesystem::path& path) {
  if (!little_endian_host()) fail(path, "big-endian hosts are not supported");

  File f(std::fopen(path.string().c_str(), "rb"));
  if (!f) fail(path, std::string("cannot open: ") + std::strerror(errno));

  const Header h = parse_header(f.get(), path);
  const std::size_t P = h.props.size();

  auto find = [&](std::string_view name) -> std::optional<std::size_t> {
    for (std::size_t k = 0; k < P; ++k) if (h.props[k] == name) return k;
    return std::nullopt;
  };
  auto need = [&](const std::string& name) -> std::size_t {
    if (auto k = find(name)) return *k;
    fail(path, "missing property '" + name + "'");
  };

  const std::size_t ix = need("x"), iy = need("y"), iz = need("z");
  const std::size_t is0 = need("scale_0"), is1 = need("scale_1"), is2 = need("scale_2");
  const std::size_t ir0 = need("rot_0"), ir1 = need("rot_1"), ir2 = need("rot_2"), ir3 = need("rot_3");
  const std::size_t iop = need("opacity");
  const std::size_t idc[3] = {need("f_dc_0"), need("f_dc_1"), need("f_dc_2")};

  // f_rest_* count decides the SH degree: 0, 9, 24 or 45 -> degree 0..3.
  std::size_t n_rest = 0;
  while (find("f_rest_" + std::to_string(n_rest))) ++n_rest;
  if (n_rest % 3 != 0) fail(path, "f_rest count " + std::to_string(n_rest) + " is not a multiple of 3");
  const int coeffs = static_cast<int>(1 + n_rest / 3);
  int degree = -1;
  for (int d = 0; d <= 3; ++d) if ((d + 1) * (d + 1) == coeffs) degree = d;
  if (degree < 0) fail(path, "f_rest count " + std::to_string(n_rest) + " is not a valid SH degree");
  std::vector<std::size_t> irest(n_rest);
  for (std::size_t j = 0; j < n_rest; ++j) irest[j] = need("f_rest_" + std::to_string(j));
  const std::size_t rest_per_ch = n_rest / 3;

  Gaussians g;
  g.n = h.n;
  g.sh_degree = degree;
  g.sh_coeffs = coeffs;
  for (auto* v : {&g.x, &g.y, &g.z, &g.sx, &g.sy, &g.sz, &g.qw, &g.qx, &g.qy, &g.qz, &g.opacity})
    v->resize(g.n);
  g.sh.resize(g.n * static_cast<std::size_t>(coeffs) * 3);

  // Read the body in chunks so peak memory is ~SoA size, not 2x.
  constexpr std::size_t CHUNK = 1 << 16;
  std::vector<float> buf(CHUNK * P);
  for (std::size_t base = 0; base < g.n; base += CHUNK) {
    const std::size_t m = std::min(CHUNK, g.n - base);
    if (std::fread(buf.data(), sizeof(float) * P, m, f.get()) != m)
      fail(path, "file truncated: expected " + std::to_string(g.n) + " vertices");
    for (std::size_t r = 0; r < m; ++r) {
      const float* v = &buf[r * P];
      const std::size_t i = base + r;
      g.x[i] = v[ix]; g.y[i] = v[iy]; g.z[i] = v[iz];
      g.sx[i] = std::exp(v[is0]); g.sy[i] = std::exp(v[is1]); g.sz[i] = std::exp(v[is2]);
      g.opacity[i] = sigmoid(v[iop]);

      // Same as torch.nn.functional.normalize (eps = 1e-12).
      const float w = v[ir0], qx = v[ir1], qy = v[ir2], qz = v[ir3];
      const float norm = std::max(std::sqrt(w * w + qx * qx + qy * qy + qz * qz), 1e-12f);
      g.qw[i] = w / norm; g.qx[i] = qx / norm; g.qy[i] = qy / norm; g.qz[i] = qz / norm;

      // File: f_dc_c, then f_rest channel-major (all rest coeffs of R, then G, then B).
      // Memory: [i][k][c], k = 0 is DC, matching forward.cu's glm::vec3 sh[k].
      float* sh = &g.sh[i * static_cast<std::size_t>(coeffs) * 3];
      for (int c = 0; c < 3; ++c) {
        sh[c] = v[idc[c]];
        for (std::size_t k = 1; k < static_cast<std::size_t>(coeffs); ++k)
          sh[k * 3 + c] = v[irest[c * rest_per_ch + (k - 1)]];
      }
    }
  }
  if (std::fgetc(f.get()) != EOF) fail(path, "trailing bytes after the last vertex");
  return g;
}

void print_stats(const Gaussians& g) {
  auto summary = [](const char* name, std::vector<float> v) {  // by value: we sort a copy
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    std::printf("  %-12s min %10.4f  p1 %10.4f  median %10.4f  p99 %10.4f  max %10.4f\n", name,
                v.front(), v[n / 100], v[n / 2], v[n - 1 - n / 100], v.back());
  };
  std::printf("n = %zu Gaussians, SH degree %d (%d coeffs/channel)\n", g.n, g.sh_degree, g.sh_coeffs);
  summary("x", g.x); summary("y", g.y); summary("z", g.z);
  summary("opacity", g.opacity);
  std::vector<float> smax(g.n);
  for (std::size_t i = 0; i < g.n; ++i) smax[i] = std::max({g.sx[i], g.sy[i], g.sz[i]});
  summary("max scale", std::move(smax));
  std::size_t bad = 0;
  for (std::size_t i = 0; i < g.n; ++i)
    if (!std::isfinite(g.x[i]) || !std::isfinite(g.sx[i]) || !std::isfinite(g.opacity[i])) ++bad;
  std::printf("  non-finite  %zu\n", bad);
}

}  // namespace splat
