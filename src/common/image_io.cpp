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
