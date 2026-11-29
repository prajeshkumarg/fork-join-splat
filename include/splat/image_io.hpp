#pragma once
// Image output. In memory an Image is always top-to-bottom (row 0 = top), RGB interleaved.
#include <filesystem>
#include "splat/types.hpp"

namespace splat {

// Float32 PFM ("PF", 3 channels), little-endian (scale -1.0). This is the exact output that
// the checker compares. Files follow the PFM convention of rows bottom-to-top: write_pfm flips
// on write and read_pfm flips back, so the in-memory image is top-to-bottom both ways.
void write_pfm(const std::filesystem::path& path, const Image& img);

// Reads a color PFM of either endianness (sign of the scale) into a top-to-bottom Image.
[[nodiscard]] Image read_pfm(const std::filesystem::path& path);

// 8-bit RGB PNG preview: clamp to [0,1] (NaN -> 0), scale by 255, round. No gamma.
// For looking at only; never used for comparison.
void write_png(const std::filesystem::path& path, const Image& img);

}  // namespace splat
