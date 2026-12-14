#!/bin/bash
# Sequential baseline for the multi-frame runs, sampled: render_seq on every STEP-th frame.
#   orbit: frames 0, STEP, 2*STEP, ... of the FRAMES-frame orbit (980 wide), using the orbit
#          cameras dumped by render_orbit --dump-cameras (they rebuild the exact same cameras)
#   train: cameras 0, STEP, ... of cameras.json at native size
# Prints the measured sum over the sampled frames and an ESTIMATE for all frames:
#   estimate = sum * N / n_sampled   (for the 360-frame orbit with STEP 10 that is exactly sum * 10)
# Writes results/multi_seq.csv (path,frame,total_ms), results/multi_seq_summary.csv.
#
# usage (repo root): bash scripts/seq_sample.sh [orbit|train|both]
# env: SCENE=train STEP=10 FRAMES= (orbit frame count, default 360; train: first FRAMES cameras)
set -u
B=${B:-build/release}; SCENE=${SCENE:-train}; STEP=${STEP:-10}; FRAMES=${FRAMES:-}; WHICH=${1:-both}
mkdir -p out/multi results
CSV=results/multi_seq.csv
echo path,frame,total_ms > "$CSV"

sample() {  # sample PATH CAMERAS_FILE N
  local p=$1 cams=$2 n=$3 k ms
  for ((k = 0; k < n; k += STEP)); do
    ms=$("$B"/render_seq --scene "data/$SCENE" --cameras "$cams" --camera $k --out out/multi/seq_frame |
         awk -F, '$1 == "total" {print $2}')
    if [ -z "$ms" ]; then echo "seq $p frame $k: FAILED"; continue; fi
    echo "$p,$k,$ms" >> "$CSV"
    echo "$(date +%T) seq $p frame $k: $ms ms"
  done
}

if [ "$WHICH" != train ]; then
  n=${FRAMES:-360}
  "$B"/render_orbit --scene "data/$SCENE" --frames "$n" --dump-cameras out/multi/orbit_cameras.json 2> /dev/null ||
    { echo "render_orbit --dump-cameras failed"; exit 1; }
  sample orbit out/multi/orbit_cameras.json "$n"
fi
if [ "$WHICH" != orbit ]; then
  n=$(python3 -c "import json; print(len(json.load(open('data/$SCENE/cameras.json'))))")
  if [ -n "$FRAMES" ] && [ "$FRAMES" -lt "$n" ]; then n=$FRAMES; fi
  sample train "data/$SCENE/cameras.json" "$n"
fi

python3 - "$CSV" "$STEP" "${FRAMES:-}" "$SCENE" <<'EOF'
import csv, json, sys
path, step, frames, scene = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rows = list(csv.DictReader(open(path)))
n_cams = len(json.load(open(f"data/{scene}/cameras.json")))
total_frames = {"orbit": int(frames or 360), "train": min(int(frames), n_cams) if frames else n_cams}
out = ["path,frames_total,frames_sampled,measured_sum_s,mean_frame_s,estimate_sum_x10_s,estimate_all_frames_s"]
print("\nseq baseline, sampled every %d frames (estimates are NOT measured)" % step)
for p in ("orbit", "train"):
    ms = [float(r["total_ms"]) for r in rows if r["path"] == p]
    if not ms: continue
    N, n, s = total_frames[p], len(ms), sum(ms) / 1000
    est = s * N / n
    out.append(f"{p},{N},{n},{s:.3f},{s/n:.3f},{s*10:.3f},{est:.3f}")
    print(f"  {p}: measured {n} of {N} frames, sum {s:.1f} s (mean {s/n:.2f} s/frame); "
          f"ESTIMATE for all {N}: {est:.1f} s (sum*10 = {s*10:.1f} s)")
open("results/multi_seq_summary.csv", "w").write("\n".join(out) + "\n")
EOF
