#!/usr/bin/env python3
"""Speedup plot + table from a bench CSV (binary,threads,run,stage,ms).

Run 1 is a warm-up and is dropped; each point is the median of the remaining runs.
Speedup is against render_seq (the separate sequential baseline), per stage.

usage: python3 scripts/plot.py results/train_cam0_crunchy2.csv
"""
import csv, statistics, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/train_cam0_crunchy2.csv")
runs = defaultdict(list)
for r in csv.DictReader(open(src)):
    if int(r["run"]) >= 2:
        runs[(r["binary"], int(r["threads"]), r["stage"])].append(float(r["ms"]))
med = {k: statistics.median(v) for k, v in runs.items()}
threads = sorted({t for (b, t, s) in med if b == "par"})
seq = lambda s: med[("seq", 1, s)]
par = lambda t, s: med[("par", t, s)]

# Fixed categorical order (reference palette slots 1..5); ideal is a quiet reference line.
series = [("total", "Whole frame", "#257de0"), ("blend", "Blend", "#f47230"),
          ("sort", "Sort", "#00b894"), ("project", "Project + cull", "#f2a600"),
          ("bin", "Bin", "#ee7fac")]
ink, quiet, grid = "#191919", "#666666", "#e6e6e6"

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=160)
ax.plot(threads, threads, color="#9c9c9c", lw=1.2, ls="--", label="Ideal", zorder=1)
for stage, name, color in series:
    ys = [seq(stage) / par(t, stage) for t in threads]
    lw = 2.6 if stage == "total" else 2.0
    ax.plot(threads, ys, color=color, lw=lw, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=1.2, label=name, zorder=3)
    ax.annotate(f"{name}  {ys[-1]:.1f}×", (threads[-1], ys[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=ink)
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks(threads); ax.set_xticklabels([str(t) for t in threads])
yt = [0.5, 1, 2, 4, 8, 16, 32, 64]
ax.set_yticks(yt); ax.set_yticklabels([f"{y:g}×" for y in yt])
ax.set_xlim(threads[0] * 0.85, threads[-1] * 1.15); ax.set_ylim(0.5, 80)
ax.set_xlabel("Threads", color=quiet); ax.set_ylabel("Speedup over sequential baseline", color=quiet)
ax.grid(True, which="major", color=grid, lw=0.8); ax.set_axisbelow(True)
for side in ("top", "right"): ax.spines[side].set_visible(False)
for side in ("left", "bottom"): ax.spines[side].set_color("#bdbdbd")
ax.tick_params(colors=quiet, labelsize=9)
t64 = threads[-1]
ax.set_title(f"{seq('total')/par(t64,'total'):.1f}× on {t64} cores: blend scales, project and bin stall past 16–32 threads",
             loc="left", fontsize=11, color=ink, fontweight="semibold", pad=22)
ax.text(0, 1.02, f"Train, camera 0, 1959×1090, median of 5 runs ({src.stem.split('_')[-1]}, AMD Opteron 6272, 64 cores)",
        transform=ax.transAxes, fontsize=8.5, color=quiet)
ax.legend(loc="upper left", frameon=False, fontsize=9)
fig.subplots_adjust(right=0.78)
out = src.parent / "speedup.png"
fig.savefig(out, facecolor="white"); print("wrote", out)

stages = ["project", "bin", "sort", "ranges", "blend", "total"]
lines = ["threads," + ",".join(f"{s}_ms" for s in stages) + ",speedup_total,efficiency"]
lines.append("seq," + ",".join(f"{seq(s):.1f}" for s in stages) + ",1.00,1.00")
for t in threads:
    sp = seq("total") / par(t, "total")
    lines.append(f"{t}," + ",".join(f"{par(t, s):.1f}" for s in stages) + f",{sp:.2f},{sp/t:.2f}")
(src.parent / "speedup_table.csv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
