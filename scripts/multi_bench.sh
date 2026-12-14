#!/bin/bash
# Multi-frame throughput (crunchy): render_orbit --batch K, i.e. K frames at once with nested
# fork-join, for
#   orbit: the 360-frame orbit at 980 wide
#   train: all training cameras at native size (Train: 301 at 1959x1090)
# at K in KS, RUNS runs each, under /usr/bin/time -v for peak memory. Then the sampled
# sequential baseline (scripts/seq_sample.sh).
# The orbit runs write their PNGs (in parallel, each frame's task writes its own) to ORBIT_OUT,
# so afterwards `scripts/make_video.sh out/orbit_1 out/orbit_1.mp4` makes the video. Video
# encoding is not part of the benchmark. The train runs use --no-write (render only).
# No numactl: default first-touch placement (interleave measured slower at 64 threads, 2026-12-13).
#
# usage (repo root, after cmake --build build/release): bash scripts/multi_bench.sh
#   It restarts itself under nohup and returns; follow with: tail -f results/multi_bench.log
# env: THREADS=64 KS="1 2 4 8 16" RUNS=3 RUNS_TRAIN=$RUNS VARIANT=b SCENE=train PATHS="orbit train"
#      SEQ=1 (0 skips the seq sampling) FRAMES= (limit frames, for a quick test)
#      ORBIT_OUT=out/orbit_1 (where the orbit frames go; not out/orbit, which holds an older run) WRITE_TRAIN=0 (1: train runs write too)
# Writes results/multi_orbit.csv, results/multi_train.csv (one row per run),
# results/multi_frames/<path>_K<K>_r<run>.csv (per-frame rows), results/multi_seq*.csv.
if [ -z "${MULTI_BENCH_BG:-}" ]; then
  mkdir -p results
  MULTI_BENCH_BG=1 nohup bash "$0" "$@" > results/multi_bench.log 2>&1 < /dev/null &
  echo "started in the background, pid $!"
  echo "follow: tail -f results/multi_bench.log"
  exit 0
fi

set -u
B=build/release; SCENE=${SCENE:-train}; T=${THREADS:-64}; KS=${KS:-"1 2 4 8 16"}; RUNS=${RUNS:-3}
RUNS_TRAIN=${RUNS_TRAIN:-$RUNS}; VARIANT=${VARIANT:-b}; SEQ=${SEQ:-1}; PATHS=${PATHS:-"orbit train"}
FRAMES=${FRAMES:-}; ORBIT_OUT=${ORBIT_OUT:-out/orbit_1}; WRITE_TRAIN=${WRITE_TRAIN:-0}
FRAMES_FLAG=""; [ -n "$FRAMES" ] && FRAMES_FLAG="--frames $FRAMES"
TIME=/usr/bin/time
if ! $TIME --version 2>&1 | grep -q GNU; then  # no GNU time: run anyway, peak_rss_mb stays empty
  echo "GNU time not found at /usr/bin/time: peak memory will be empty"
  notime() { local o=$3; shift 3; "$@"; : > "$o"; }; TIME=notime
fi
mkdir -p out/multi results/multi_frames
echo "start $(date)  host $(hostname)  threads $T  variant $VARIANT  K: $KS  runs $RUNS (train $RUNS_TRAIN)" \
     "${FRAMES:+frames $FRAMES}"

for p in $PATHS; do
  CSV=results/multi_$p.csv
  echo path,variant,K,run,frames,width,height,workers,writes,wall_s,fps,end_to_end_s,peak_rss_mb > "$CSV"
  runs=$RUNS; [ "$p" = train ] && runs=$RUNS_TRAIN
  if [ "$p" = orbit ]; then WRITE_FLAG="--out-dir $ORBIT_OUT"
  elif [ "$WRITE_TRAIN" = 1 ]; then WRITE_FLAG="--out-dir out/train"
  else WRITE_FLAG="--no-write"; fi
  for K in $KS; do for r in $(seq 1 "$runs"); do
    PARLAY_NUM_THREADS=$T $TIME -v -o out/multi/time.txt "$B"/render_orbit --scene "data/$SCENE" --path "$p" \
      --batch "$K" --variant "$VARIANT" $WRITE_FLAG $FRAMES_FLAG --csv "results/multi_frames/${p}_K${K}_r$r.csv" \
      > out/multi/stdout.txt 2> out/multi/stderr.txt
    status=$?
    summary=$(grep '^summary' out/multi/stdout.txt)
    if [ $status -ne 0 ] || [ -z "$summary" ]; then
      echo "$(date +%T) FAILED $p K=$K run $r (exit $status):"; tail -3 out/multi/stderr.txt; continue
    fi
    rss=$(awk -F: '/Maximum resident set size/ {gsub(/ /, "", $2); printf "%.1f", $2 / 1024}' out/multi/time.txt)
    # "summary path orbit variant b frames 360 batch 8 ..." -> key/value pairs
    echo "$summary" | awk -v run="$r" -v rss="$rss" '{
      for (i = 2; i < NF; i += 2) v[$i] = $(i + 1)
      print v["path"] "," v["variant"] "," v["batch"] "," run "," v["frames"] "," v["width"] "," v["height"] "," \
            v["workers"] "," v["writes"] "," v["wall_s"] "," v["fps"] "," v["end_to_end_s"] "," rss }' >> "$CSV"
    echo "$(date +%T) $p K=$K run $r: $(tail -1 "$CSV")"
  done; done
done

if [ "$SEQ" = 1 ]; then
  echo; echo "sequential baseline (sampled)"
  WHICH=both; [ "$PATHS" = orbit ] && WHICH=orbit; [ "$PATHS" = train ] && WHICH=train
  SCENE=$SCENE FRAMES=$FRAMES bash scripts/seq_sample.sh "$WHICH"
fi

python3 - "$SEQ" $PATHS <<'EOF'
import csv, os, statistics as st, sys
seq = {}
if sys.argv[1] == "1" and os.path.exists("results/multi_seq_summary.csv"):  # only this run's seq
    for r in csv.DictReader(open("results/multi_seq_summary.csv")):
        seq[r["path"]] = float(r["estimate_all_frames_s"])
for p in sys.argv[2:]:
    f = f"results/multi_{p}.csv"
    if not os.path.exists(f): continue
    rows = list(csv.DictReader(open(f)))
    if not rows: continue
    ks = sorted({int(r["K"]) for r in rows})
    med = lambda k, col: st.median(float(r[col]) for r in rows if int(r["K"]) == k and r[col] != "")
    has_rss = any(r["peak_rss_mb"] for r in rows)
    r0 = rows[0]
    print(f"\n{p}: {r0['frames']} frames at {r0['width']}x{r0['height']}, variant {r0['variant']}, "
          f"{r0['workers']} workers, PNG writes {r0['writes']}, "
          f"median of {sum(1 for r in rows if int(r['K']) == ks[0])} runs")
    print(f"{'K':>4}{'wall_s':>11}{'fps':>8}{'vs K=1':>8}{'end_to_end_s':>14}{'peak_MB':>10}"
          + (f"{'vs seq (est.)':>15}" if p in seq else ""))
    for k in ks:
        w = med(k, "wall_s")
        line = (f"{k:>4}{w:11.2f}{med(k, 'fps'):8.2f}{med(ks[0], 'wall_s') / w:7.2f}x"
                f"{med(k, 'end_to_end_s'):14.2f}" + (f"{med(k, 'peak_rss_mb'):10.0f}" if has_rss else f"{'-':>10}"))
        if p in seq: line += f"{seq[p] / w:14.1f}x"
        print(line)
    if p in seq: print(f"  seq ESTIMATE for all frames: {seq[p]:.1f} s (sampled, see results/multi_seq_summary.csv)")
EOF
[[ " $PATHS " == *" orbit "* ]] && echo "orbit frames of the last run are in $ORBIT_OUT; make the video with: scripts/make_video.sh $ORBIT_OUT ${ORBIT_OUT}.mp4"
echo "end $(date)"
