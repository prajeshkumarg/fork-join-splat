#pragma once
// Image output. In memory an Image is always top-to-bottom (row 0 = top), RGB interleaved.
#include <filesystem>
#include <string>
#include "splat/types.hpp"

namespace splat {

// Float32 PFM ("PF", 3 channels), little-endian (scale -1.0). This is the exact output that
// the checker compares. Files follow the PFM convention of rows bottom-to-top: write_pfm flips
// on write and read_pfm flips back, so the in-memory image is top-to-bottom both ways.
void write_pfm(const std::filesystem::path& path, const Image& img);

// Reads a color PFM of either endianness (sign of the scale) into a top-to-bottom Image.
[[nodiscard]] Image read_pfm(const std::filesystem::path& path);

// NumPy .npy holding a float32 RGB image, for gsplat ground truth. Strict on purpose:
// dtype must be '<f4', fortran_order must be False, and the shape must be (H,W,3) or (3,H,W).
// Anything else is rejected with a message instead of being converted. Row 0 = top, as numpy
// stores it. If `layout` is non-null it receives "HWC" or "CHW" (what the file held).
[[nodiscard]] Image read_npy(const std::filesystem::path& path, std::string* layout = nullptr);

// 8-bit RGB PNG preview: clamp to [0,1] (NaN -> 0), scale by 255, round. No gamma.
// For looking at only; never used for comparison.
void write_png(const std::filesystem::path& path, const Image& img);

}  // namespace splat
