#!/bin/sh
# Turns render_orbit's frames (out/orbit/frame_000.png ...) into out/orbit.mp4 at 30 fps.
# Run from the repo root after render_orbit.
# yuv420p needs even width and height (980 wide gives 545 rows), so the crop drops the last
# row/column when a size is odd.
set -e
ffmpeg -y -framerate 30 -i out/orbit/frame_%03d.png -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0" \
  -c:v libx264 -pix_fmt yuv420p -crf 18 out/orbit.mp4
