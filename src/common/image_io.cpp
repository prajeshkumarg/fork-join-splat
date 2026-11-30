#include "splat/image_io.hpp"

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace splat {
namespace {

struct FileCloser {
  void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

[[noreturn]] void fail(const char* kind, const std::filesystem::path& p, const std::string& msg) {
  throw std::runtime_error(std::string(kind) + " " + p.string() + ": " + msg);
}

bool little_endian_host() {
  const std::uint32_t one = 1;
  unsigned char b;
  std::memcpy(&b, &one, 1);
  return b == 1;
}

void check_shape(const char* kind, const std::filesystem::path& p, const Image& img) {
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb.size() != static_cast<std::size_t>(img.width) * img.height * 3)
    fail(kind, p, "image has inconsistent size");
}

File open(const char* kind, const std::filesystem::path& p, const char* mode) {
  File f(std::fopen(p.string().c_str(), mode));
  if (!f) fail(kind, p, std::string("cannot open: ") + std::strerror(errno));
  return f;
}

}  // namespace

void write_pfm(const std::filesystem::path& path, const Image& img) {
  check_shape("PFM", path, img);
  if (!little_endian_host()) fail("PFM", path, "big-endian hosts are not supported");
  File f = open("PFM", path, "wb");
  if (std::fprintf(f.get(), "PF\n%d %d\n-1.0\n", img.width, img.height) < 0) fail("PFM", path, "write failed");
  const std::size_t row = static_cast<std::size_t>(img.width) * 3;
  for (int y = img.height - 1; y >= 0; --y)  // PFM rows are bottom-to-top
    if (std::fwrite(&img.rgb[static_cast<std::size_t>(y) * row], sizeof(float), row, f.get()) != row)
      fail("PFM", path, "write failed");
  if (std::fclose(f.release()) != 0) fail("PFM", path, "write failed on close");
}

Image read_pfm(const std::filesystem::path& path) {
  File f = open("PFM", path, "rb");

  // Header: three whitespace-separated tokens after the magic, then exactly one
  // whitespace byte before the binary data (consumed along with the scale token).
  auto token = [&]() {
    std::string t;
    int c;
    while ((c = std::fgetc(f.get())) != EOF && std::isspace(c)) {}
    while (c != EOF && !std::isspace(c)) {
      t.push_back(static_cast<char>(c));
      if (t.size() > 32) fail("PFM", path, "malformed header");
      c = std::fgetc(f.get());
    }
    return t;
  };
  auto to_int = [&](const std::string& t) {
    int v = 0;
    auto [ptr, ec] = std::from_chars(t.data(), t.data() + t.size(), v);
    if (ec != std::errc{} || ptr != t.data() + t.size() || v <= 0 || v > 1 << 16)
      fail("PFM", path, "bad image size '" + t + "'");
    return v;
  };

  const std::string magic = token();
  if (magic == "Pf") fail("PFM", path, "grayscale PFM is not supported (need 'PF')");
  if (magic != "PF") fail("PFM", path, "not a color PFM (missing 'PF' magic)");
  const int w = to_int(token());
  const int h = to_int(token());
  const std::string scale_tok = token();
  char* end = nullptr;
  const double scale = std::strtod(scale_tok.c_str(), &end);
  if (scale_tok.empty() || end != scale_tok.c_str() + scale_tok.size() || scale == 0 || !std::isfinite(scale))
    fail("PFM", path, "bad scale '" + scale_tok + "'");
  const bool swap = (scale < 0) != little_endian_host();

  Image img(w, h);
  const std::size_t row = static_cast<std::size_t>(w) * 3;
  for (int y = h - 1; y >= 0; --y) {
    float* dst = &img.rgb[static_cast<std::size_t>(y) * row];
    if (std::fread(dst, sizeof(float), row, f.get()) != row) fail("PFM", path, "file truncated");
    if (swap)
      for (std::size_t k = 0; k < row; ++k) {
        std::uint32_t u;
        std::memcpy(&u, &dst[k], 4);
        u = (u >> 24) | ((u >> 8) & 0xff00u) | ((u << 8) & 0xff0000u) | (u << 24);
        std::memcpy(&dst[k], &u, 4);
      }
  }
  if (std::fgetc(f.get()) != EOF) fail("PFM", path, "trailing bytes after the pixel data");
  return img;
}

Image read_npy(const std::filesystem::path& path, std::string* layout) {
  File f = open("NPY", path, "rb");
  if (!little_endian_host()) fail("NPY", path, "big-endian hosts are not supported");

  // Preamble: "\x93NUMPY", major, minor, header length (u16 for v1, u32 for v2/v3).
  unsigned char pre[8];
  if (std::fread(pre, 1, 8, f.get()) != 8 || std::memcmp(pre, "\x93NUMPY", 6) != 0)
    fail("NPY", path, "not a .npy file (missing \\x93NUMPY magic)");
  const int major = pre[6];
  std::uint32_t hlen = 0;
  if (major == 1) {
    unsigned char b[2];
    if (std::fread(b, 1, 2, f.get()) != 2) fail("NPY", path, "file truncated");
    hlen = b[0] | (b[1] << 8);
  } else if (major == 2 || major == 3) {
    unsigned char b[4];
    if (std::fread(b, 1, 4, f.get()) != 4) fail("NPY", path, "file truncated");
    hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (std::uint32_t(b[3]) << 24);
  } else {
    fail("NPY", path, "unsupported .npy version " + std::to_string(major));
  }
  if (hlen > 1 << 16) fail("NPY", path, "header too large");
  std::string hdr(hlen, '\0');
  if (std::fread(hdr.data(), 1, hlen, f.get()) != hlen) fail("NPY", path, "file truncated");

  // The header is a Python dict literal, e.g.
  //   {'descr': '<f4', 'fortran_order': False, 'shape': (1090, 1959, 3), }
  auto value_after = [&](const char* key) {
    const std::size_t k = hdr.find(std::string("'") + key + "'");
    if (k == std::string::npos) fail("NPY", path, std::string("header has no '") + key + "'");
    std::size_t p = hdr.find(':', k);
    if (p == std::string::npos) fail("NPY", path, "malformed header");
    ++p;
    while (p < hdr.size() && hdr[p] == ' ') ++p;
    return p;
  };

  std::size_t p = value_after("descr");
  if (p >= hdr.size() || (hdr[p] != '\'' && hdr[p] != '"')) fail("NPY", path, "malformed 'descr'");
  const std::size_t q = hdr.find(hdr[p], p + 1);
  if (q == std::string::npos) fail("NPY", path, "malformed 'descr'");
  const std::string descr = hdr.substr(p + 1, q - p - 1);
  if (descr != "<f4") {
    std::string what = descr == "<f8"                     ? " (float64: save with .astype(np.float32))"
                       : descr == "|u1"                   ? " (uint8: save the float32 render before converting to 8-bit)"
                       : descr == ">f4"                   ? " (big-endian float32)"
                                                          : "";
    fail("NPY", path, "dtype '" + descr + "' is not supported, need little-endian float32 '<f4'" + what);
  }

  p = value_after("fortran_order");
  if (hdr.compare(p, 4, "True") == 0)
    fail("NPY", path, "fortran_order is True; save with np.ascontiguousarray(img)");
  if (hdr.compare(p, 5, "False") != 0) fail("NPY", path, "malformed 'fortran_order'");

  p = value_after("shape");
  if (p >= hdr.size() || hdr[p] != '(') fail("NPY", path, "malformed 'shape'");
  const std::size_t close = hdr.find(')', p);
  if (close == std::string::npos) fail("NPY", path, "malformed 'shape'");
  std::vector<long long> shape;
  for (std::size_t i = p + 1; i < close;) {
    while (i < close && (hdr[i] == ' ' || hdr[i] == ',')) ++i;
    if (i >= close) break;
    long long v = 0;
    auto [ptr, ec] = std::from_chars(hdr.data() + i, hdr.data() + close, v);
    if (ec != std::errc{} || v < 0) fail("NPY", path, "malformed 'shape'");
    shape.push_back(v);
    i = static_cast<std::size_t>(ptr - hdr.data());
  }
  auto shape_str = [&] {
    std::string s = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + ")";
  };
  if (shape.size() != 3) fail("NPY", path, "shape " + shape_str() + " is not (H,W,3) or (3,H,W)");
  const bool hwc = shape[2] == 3, chw = shape[0] == 3;
  if (hwc && chw) fail("NPY", path, "shape " + shape_str() + " is ambiguous between (H,W,3) and (3,H,W)");
  if (!hwc && !chw) fail("NPY", path, "shape " + shape_str() + " is not (H,W,3) or (3,H,W)");
  const long long H = hwc ? shape[0] : shape[1], W = hwc ? shape[1] : shape[2];
  if (H <= 0 || W <= 0 || H > 1 << 16 || W > 1 << 16) fail("NPY", path, "bad image size in shape " + shape_str());

  Image img(static_cast<int>(W), static_cast<int>(H));
  const std::size_t n = img.rgb.size();
  if (hwc) {
    if (std::fread(img.rgb.data(), sizeof(float), n, f.get()) != n) fail("NPY", path, "file truncated");
  } else {
    std::vector<float> planar(n);
    if (std::fread(planar.data(), sizeof(float), n, f.get()) != n) fail("NPY", path, "file truncated");
    const std::size_t plane = static_cast<std::size_t>(W) * H;
    for (std::size_t i = 0; i < plane; ++i)
      for (std::size_t c = 0; c < 3; ++c) img.rgb[i * 3 + c] = planar[c * plane + i];
  }
  if (std::fgetc(f.get()) != EOF) fail("NPY", path, "trailing bytes after the array data");
  if (layout) *layout = hwc ? "HWC" : "CHW";
  return img;
}

void write_png(const std::filesystem::path& path, const Image& img) {
  check_shape("PNG", path, img);
  std::vector<unsigned char> px(img.rgb.size());
  for (std::size_t i = 0; i < px.size(); ++i) {
    float v = img.rgb[i];
    v = v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;  // also maps NaN to 0
    px[i] = static_cast<unsigned char>(std::lround(v * 255.0f));
  }
  if (!stbi_write_png(path.string().c_str(), img.width, img.height, 3, px.data(), img.width * 3))
    fail("PNG", path, "write failed");
}

}  // namespace splat
