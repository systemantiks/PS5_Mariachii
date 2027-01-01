#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Summarise the 30-present samples in a klog capture.

  analyze_run.py LOG [--from HH:MM:SS] [--to HH:MM:SS] [--series N] [--min-draws D]

Fields (window averages unless marked *last frame*):
  dt    frame interval            gc   guest work between presents
  ps    guest blocked in Present waiting for the snapshot barrier
  pt    part of ps spent before the seal, parsing submissions queued ahead of the Present
  pc    pacing sleep              pw   present wait      spg  guest syncpoint wait
  gpu*  GPU busy time             parse* vb* tex* rec* wait*  host pipeline stages
  sw    guest swap interval (2 = the title asks for 30 FPS)
"""
import argparse
import re
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("log")
parser.add_argument("--from", dest="t0", default="")
parser.add_argument("--to", dest="t1", default="")
parser.add_argument("--series", type=int, default=0, help="print every Nth sample")
parser.add_argument("--min-draws", type=int, default=0)
args = parser.parse_args()

rows = []
mem = []
notes = []
for line in open(args.log, errors="replace"):
    stamp = line[1:9] if line.startswith("[") else ""
    if args.t0 and stamp < args.t0 or args.t1 and stamp > args.t1:
        continue
    m = re.search(r"nx2:vi2: Present #(\d+) \| passes=(\d+) draws=(\d+)", line)
    if m:
        row = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line)}
        row.update(t=stamp, n=int(m[1]), passes=int(m[2]), draws=int(m[3]))
        rows.append(row)
        continue
    m = re.search(r"dm_free=(\d+) MiB largest=(\d+) MiB", line)
    if m:
        mem.append((stamp, int(m[1]), int(m[2])))
    if re.search(r"OOM|out of memory|CRASH|Unhandled|SIGSEGV|FpcrExactMode|swap.*demand=[1-9]", line):
        notes.append(line.strip()[:200])

rows = [r for r in rows if r["draws"] >= args.min_draws and r.get("dt", 0) > 0]
if not rows:
    raise SystemExit("no present samples in range")


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


secs = sum(r["dt"] * 30 for r in rows) / 1000
print(f"{len(rows)} samples, about {secs:.0f} s of frames, {rows[0]['t']}..{rows[-1]['t']}, "
      f"presents #{rows[0]['n']}..#{rows[-1]['n']}")
print("swap intervals:", {int(s): sum(r["sw"] == s for r in rows) for s in sorted({r["sw"] for r in rows})})
fps = [1000 / r["dt"] for r in rows]
print(f"FPS  min {min(fps):.1f}  p10 {pct(fps, .10):.1f}  median {statistics.median(fps):.1f}  "
      f"p90 {pct(fps, .90):.1f}  max {max(fps):.1f}   time-weighted mean {30 * len(rows) / secs:.1f}")
bands = [(0, 15), (15, 20), (20, 25), (25, 29), (29, 31), (31, 45), (45, 58), (58, 999)]
total = sum(r["dt"] for r in rows)
print("share of time by FPS band: " + "  ".join(
    f"{lo}-{hi if hi < 999 else ''}: {100 * sum(r['dt'] for r in rows if lo <= 1000 / r['dt'] < hi) / total:.0f}%"
    for lo, hi in bands))
print(f"{'field':7}{'p10':>8}{'median':>8}{'p90':>8}{'max':>8}")
for key in "dt gc ps pt pc pw spg gpu parse vb tex rec wait avg30 draws passes".split():
    vals = [r.get(key, 0.0) for r in rows]
    print(f"{key:7}{pct(vals, .10):8.2f}{statistics.median(vals):8.2f}{pct(vals, .90):8.2f}{max(vals):8.2f}")
if mem:
    frees = [m[1] for m in mem]
    print(f"dm_free MiB: first {frees[0]}  min {min(frees)}  last {frees[-1]}  ({len(frees)} reports)")
for note in notes[:8]:
    print("note:", note)
if args.series:
    print(f"{'time':9}{'#':>7}{'fps':>6}{'dt':>7}{'gc':>7}{'ps':>6}{'pc':>6}{'gpu':>6}{'parse':>6}{'rec':>6}{'sw':>3}{'passes':>7}{'draws':>6}")
    for r in rows[::args.series]:
        print(f"{r['t']:9}{r['n']:7d}{1000 / r['dt']:6.1f}{r['dt']:7.2f}{r.get('gc', 0):7.2f}{r.get('ps', 0):6.2f}"
              f"{r.get('pc', 0):6.2f}{r.get('gpu', 0):6.2f}{r.get('parse', 0):6.2f}{r.get('rec', 0):6.2f}"
              f"{int(r['sw']):3d}{r['passes']:7d}{r['draws']:6d}")
