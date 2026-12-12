#include "splat/camera.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splat {
namespace {

[[noreturn]] void fail(const std::filesystem::path& p, const std::string& msg) {
  throw std::runtime_error("cameras " + p.string() + ": " + msg);
}

// Minimal JSON DOM: enough for cameras.json (objects, arrays, numbers, strings).
struct Json {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool boolean = false;
  double number = 0;
  std::string string;
  std::vector<Json> items;        // array elements, or object values
  std::vector<std::string> keys;  // object keys, parallel to items

  const Json* get(std::string_view key) const {
    for (std::size_t i = 0; i < keys.size(); ++i)
      if (keys[i] == key) return &items[i];
    return nullptr;
  }
};

class Parser {
 public:
  Parser(const std::string& text, const std::filesystem::path& path) : s_(text), path_(path) {}

  Json document() {
    Json v = value(0);
    ws();
    if (i_ != s_.size()) error("trailing characters after the top-level value");
    return v;
  }

 private:
  const std::string& s_;
  const std::filesystem::path& path_;
  std::size_t i_ = 0;

  [[noreturn]] void error(const std::string& what) const {
    const auto line = 1 + std::count(s_.begin(), s_.begin() + std::min(i_, s_.size()), '\n');
    fail(path_, "JSON error at line " + std::to_string(line) + ": " + what);
  }
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
  }
  bool eat(char c) {
    ws();
    if (i_ < s_.size() && s_[i_] == c) { ++i_; return true; }
    return false;
  }
  void expect(char c) {
    if (!eat(c)) error(std::string("expected '") + c + "'");
  }
  bool literal(std::string_view word) {
    if (s_.compare(i_, word.size(), word) != 0) return false;
    i_ += word.size();
    return true;
  }

  Json value(int depth) {
    if (depth > 64) error("nesting too deep");
    ws();
    if (i_ >= s_.size()) error("unexpected end of input");
    Json v;
    const char c = s_[i_];
    if (c == '{') {
      ++i_;
      v.kind = Json::Kind::Object;
      if (eat('}')) return v;
      do {
        ws();
        if (i_ >= s_.size() || s_[i_] != '"') error("expected a string key");
        v.keys.push_back(string());
        expect(':');
        v.items.push_back(value(depth + 1));
      } while (eat(','));
      expect('}');
    } else if (c == '[') {
      ++i_;
      v.kind = Json::Kind::Array;
      if (eat(']')) return v;
      do v.items.push_back(value(depth + 1));
      while (eat(','));
      expect(']');
    } else if (c == '"') {
      v.kind = Json::Kind::String;
      v.string = string();
    } else if (literal("true")) {
      v.kind = Json::Kind::Bool;
      v.boolean = true;
    } else if (literal("false")) {
      v.kind = Json::Kind::Bool;
    } else if (literal("null")) {
      v.kind = Json::Kind::Null;
    } else {
      v.kind = Json::Kind::Number;
      v.number = number();
    }
    return v;
  }

  std::string string() {  // at the opening quote
    ++i_;
    std::string out;
    while (true) {
      if (i_ >= s_.size()) error("unterminated string");
      const char c = s_[i_++];
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      if (i_ >= s_.size()) error("unterminated string");
      switch (const char e = s_[i_++]) {
        case '"': case '\\': case '/': out += e; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u':  // kept verbatim: only image names are strings, and we only print them
          if (i_ + 4 > s_.size()) error("bad \\u escape");
          out += "\\u";
          out.append(s_, i_, 4);
          i_ += 4;
          break;
        default: error(std::string("bad escape '\\") + e + "'");
      }
    }
  }

  double number() {
    std::size_t j = i_;
    while (j < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[j])) || s_[j] == '-' ||
                             s_[j] == '+' || s_[j] == '.' || s_[j] == 'e' || s_[j] == 'E'))
      ++j;
    if (j == i_) error(std::string("unexpected character '") + s_[i_] + "'");
    const std::string tok = s_.substr(i_, j - i_);
    char* end = nullptr;
    const double d = std::strtod(tok.c_str(), &end);
    if (end != tok.c_str() + tok.size() || !std::isfinite(d)) error("bad number '" + tok + "'");
    i_ = j;
    return d;
  }
};

Json read_cameras_json(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail(path, std::string("cannot open: ") + std::strerror(errno));
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  Json root = Parser(text, path).document();
  if (root.kind != Json::Kind::Array) fail(path, "top level must be an array of cameras");
  return root;
}

// Builds Camera `index` from its JSON object (see load_camera for the resolution rules).
Camera camera_from_json(const Json& c, const std::filesystem::path& path, int index, int width, int height) {
  const std::string where = "camera " + std::to_string(index) + ": ";
  if (c.kind != Json::Kind::Object) fail(path, where + "not a JSON object");

  auto field = [&](const char* key) -> const Json& {
    const Json* v = c.get(key);
    if (!v) fail(path, where + "missing '" + key + "'");
    return *v;
  };
  auto number = [&](const Json& v, const std::string& what) {
    if (v.kind != Json::Kind::Number) fail(path, where + what + " is not a number");
    return v.number;
  };
  auto vec3 = [&](const Json& v, const std::string& what) {
    if (v.kind != Json::Kind::Array || v.items.size() != 3) fail(path, where + what + " must be 3 numbers");
    return std::array<double, 3>{number(v.items[0], what), number(v.items[1], what), number(v.items[2], what)};
  };
  auto positive_int = [&](const char* key) {
    const double d = number(field(key), std::string("'") + key + "'");
    if (!(d >= 1 && d <= 1 << 16) || d != std::floor(d))
      fail(path, where + "'" + key + "' must be a positive integer");
    return static_cast<int>(d);
  };

  const int W0 = positive_int("width"), H0 = positive_int("height");
  const double fx0 = number(field("fx"), "'fx'"), fy0 = number(field("fy"), "'fy'");
  if (!(fx0 > 0) || !(fy0 > 0)) fail(path, where + "'fx'/'fy' must be positive");
  const std::array<double, 3> pos = vec3(field("position"), "'position'");

  // rotation: camera-to-world, given as 3 rows.
  const Json& rot = field("rotation");
  if (rot.kind != Json::Kind::Array || rot.items.size() != 3) fail(path, where + "'rotation' must be 3 rows");
  double c2w[3][3];
  for (int i = 0; i < 3; ++i) {
    const auto row = vec3(rot.items[i], "'rotation' row " + std::to_string(i));
    for (int j = 0; j < 3; ++j) c2w[i][j] = row[j];
  }
  double orth_err = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double dot = 0;
      for (int k = 0; k < 3; ++k) dot += c2w[i][k] * c2w[j][k];
      orth_err = std::max(orth_err, std::abs(dot - (i == j ? 1.0 : 0.0)));
    }
  const double det = c2w[0][0] * (c2w[1][1] * c2w[2][2] - c2w[1][2] * c2w[2][1]) -
                     c2w[0][1] * (c2w[1][0] * c2w[2][2] - c2w[1][2] * c2w[2][0]) +
                     c2w[0][2] * (c2w[1][0] * c2w[2][1] - c2w[1][1] * c2w[2][0]);
  if (orth_err > 1e-4 || det < 0) fail(path, where + "'rotation' is not a proper rotation matrix");

  // Resolution and focal scaling.
  int W = W0, H = H0;
  if (width > 0 && height > 0) {
    W = width;
    H = height;
  } else if (width > 0) {
    W = width;
    H = std::max(1, static_cast<int>(std::lround(static_cast<double>(width) * H0 / W0)));
  } else if (height > 0) {
    H = height;
    W = std::max(1, static_cast<int>(std::lround(static_cast<double>(height) * W0 / H0)));
  }

  Camera cam;
  cam.index = index;
  if (const Json* name = c.get("img_name"); name && name->kind == Json::Kind::String) cam.name = name->string;
  cam.width = W;
  cam.height = H;
  cam.fx = static_cast<float>(fx0 * W / W0);
  cam.fy = static_cast<float>(fy0 * H / H0);
  // world-to-camera: R = c2wᵀ, t = -R · position. Done in double, stored as float.
  for (int i = 0; i < 3; ++i) {
    double t = 0;
    for (int j = 0; j < 3; ++j) {
      cam.R_w2c[i * 3 + j] = static_cast<float>(c2w[j][i]);
      t -= c2w[j][i] * pos[j];
    }
    cam.t_w2c[i] = static_cast<float>(t);
    cam.center[i] = static_cast<float>(pos[i]);
  }
  return cam;
}

}  // namespace

Camera load_camera(const std::filesystem::path& path, int index, int width, int height) {
  const Json root = read_cameras_json(path);
  const int count = static_cast<int>(root.items.size());
  if (index < 0 || index >= count)
    fail(path, "camera " + std::to_string(index) + " out of range (file has " + std::to_string(count) +
                   " cameras: 0.." + std::to_string(count - 1) + ")");
  return camera_from_json(root.items[static_cast<std::size_t>(index)], path, index, width, height);
}

std::vector<Camera> load_cameras(const std::filesystem::path& path, int width, int height) {
  const Json root = read_cameras_json(path);
  if (root.items.empty()) fail(path, "no cameras in the file");
  std::vector<Camera> cams;
  cams.reserve(root.items.size());
  for (std::size_t i = 0; i < root.items.size(); ++i)
    cams.push_back(camera_from_json(root.items[i], path, static_cast<int>(i), width, height));
  return cams;
}

void print_camera(const Camera& cam) {
  std::printf("camera %d (%s): %dx%d, fx %.4f fy %.4f, center (%.4f, %.4f, %.4f)\n", cam.index,
              cam.name.empty() ? "unnamed" : cam.name.c_str(), cam.width, cam.height, cam.fx, cam.fy,
              cam.center[0], cam.center[1], cam.center[2]);
}

}  // namespace splat
