#include "splat/cli.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "splat/ply.hpp"

namespace splat {
namespace {

void usage(const char* prog) {
  std::fprintf(stderr,
               "usage: %s (--scene DIR | --ply FILE --cameras FILE) [options]\n"
               "  --scene DIR      e.g. data/train: DIR/point_cloud/iteration_N/point_cloud.ply\n"
               "                   and DIR/cameras.json\n"
               "  --ply FILE       scene file (overrides the --scene default)\n"
               "  --cameras FILE   cameras.json (overrides the --scene default)\n"
               "  --iter N         training iteration, default 30000\n"
               "  --camera K       camera index in cameras.json, default 0\n"
               "  --width W        output width; fx is scaled by W/W0 (default: native)\n"
               "  --height H       output height; fy is scaled by H/H0. With only one of\n"
               "                   --width/--height, the other keeps the native aspect ratio\n"
               "  --bg R,G,B       background color, floats in [0,1], default 0,0,0\n"
               "  --out BASE       writes BASE.pfm and BASE.png, default out/%s_cam<K>\n"
               "  --info           load and print scene and camera stats only\n",
               prog, prog);
}

[[noreturn]] void bad(const char* prog, const std::string& msg) {
  std::fprintf(stderr, "%s: %s\n", prog, msg.c_str());
  usage(prog);
  std::exit(2);
}

int to_int(const char* prog, std::string_view flag, std::string_view s, int lo, int hi) {
  int v = 0;
  auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc{} || ptr != s.data() + s.size() || v < lo || v > hi)
    bad(prog, std::string(flag) + " expects an integer in [" + std::to_string(lo) + ", " +
                  std::to_string(hi) + "], got '" + std::string(s) + "'");
  return v;
}

std::array<float, 3> to_rgb(const char* prog, const std::string& s) {
  std::array<float, 3> rgb{};
  std::size_t pos = 0;
  for (int c = 0; c < 3; ++c) {
    const std::size_t comma = s.find(',', pos);
    if ((c < 2) != (comma != std::string::npos)) bad(prog, "--bg expects R,G,B, got '" + s + "'");
    const std::string part = s.substr(pos, c < 2 ? comma - pos : std::string::npos);
    char* end = nullptr;
    const double v = std::strtod(part.c_str(), &end);
    if (part.empty() || end != part.c_str() + part.size() || !(v >= 0.0 && v <= 1.0))
      bad(prog, "--bg components must be numbers in [0,1], got '" + s + "'");
    rgb[c] = static_cast<float>(v);
    pos = comma + 1;
  }
  return rgb;
}

}  // namespace

Options parse_options(int argc, char** argv, const char* prog) {
  Options o;
  std::filesystem::path scene;
  for (int a = 1; a < argc; ++a) {
    const std::string_view arg = argv[a];
    auto next = [&]() -> std::string {
      if (a + 1 >= argc) bad(prog, std::string(arg) + " needs a value");
      return argv[++a];
    };
    if (arg == "--help" || arg == "-h") { usage(prog); std::exit(0); }
    else if (arg == "--scene") scene = next();
    else if (arg == "--ply") o.ply = next();
    else if (arg == "--cameras") o.cameras = next();
    else if (arg == "--iter") o.iter = to_int(prog, arg, next(), 0, 1 << 30);
    else if (arg == "--camera") o.camera = to_int(prog, arg, next(), 0, 1 << 20);
    else if (arg == "--width") o.width = to_int(prog, arg, next(), 1, 16384);
    else if (arg == "--height") o.height = to_int(prog, arg, next(), 1, 16384);
    else if (arg == "--bg") o.bg = to_rgb(prog, next());
    else if (arg == "--out") o.out = next();
    else if (arg == "--info") o.info = true;
    else bad(prog, "unknown argument '" + std::string(arg) + "'");
  }

  if (o.ply.empty()) {
    if (scene.empty()) bad(prog, "need --scene DIR or --ply FILE");
    o.ply = scene_ply_path(scene, o.iter);
  }
  if (o.cameras.empty() && !scene.empty()) o.cameras = scene / "cameras.json";
  if (o.out.empty()) o.out = std::filesystem::path("out") / (std::string(prog) + "_cam" + std::to_string(o.camera));
  if (o.out.extension() == ".pfm" || o.out.extension() == ".png") o.out.replace_extension();
  return o;
}

}  // namespace splat
