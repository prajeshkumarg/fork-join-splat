#!/bin/sh
# Turns render_orbit's frames (DIR/frame_000.png ...) into OUT at 30 fps.
# usage (repo root): scripts/make_video.sh [DIR] [OUT]   defaults: out/orbit out/orbit.mp4
# yuv420p needs even width and height (980 wide gives 545 rows), so the crop drops the last
# row/column when a size is odd.
set -e
DIR=${1:-out/orbit}
OUT=${2:-out/orbit.mp4}
ffmpeg -y -framerate 30 -i "$DIR/frame_%03d.png" -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0" \
  -c:v libx264 -pix_fmt yuv420p -crf 18 "$OUT"
