#!/usr/bin/env python
"""Progress report for the grid: per cell, images done / expected, failed images, mean time per
image, and the remaining time. Used by scripts/status.sh."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

TASKS = ["inpainting", "sr4"]
DATASETS = ["celebahq", "bedroom", "church"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--n-expect", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1, help="parallel workers, for the wall-clock estimate")
    a = ap.parse_args()
    root = Path(a.runs_dir)
    rows, tot_rem_s = [], 0.0
    sec_by_method = {}
    cells = []
    for task in TASKS:
        for tgt in DATASETS:
            for cell in sorted((root / task / tgt).glob("*_*/seed*")):
                cells.append((task, tgt, cell))
    for task, tgt, cell in cells:
        js = [json.loads(p.read_text()) for p in (cell / "per_image").glob("*.json")]
        secs = [j.get("seconds_total", 0) for j in js]
        m = cell.parent.name.split("_")[0]
        sec_by_method.setdefault(m, []).extend(secs)
    mean_sec = {m: (sum(v) / len(v) if v else None) for m, v in sec_by_method.items()}
    now = time.time()
    for task, tgt, cell in cells:
        pi = list((cell / "per_image").glob("*.json"))
        failed = sorted(p.stem for p in (cell / "failed").glob("*.txt"))
        m = cell.parent.name.split("_")[0]
        done = len(pi)
        mt = [p.stat().st_mtime for p in pi]
        if (cell / "log.txt").exists():
            mt.append((cell / "log.txt").stat().st_mtime)
        last = max(mt, default=None)
        active = last is not None and now - last < 600 and done < a.n_expect  # log line every <=100 iters
        rem = max(a.n_expect - done, 0)
        ms = mean_sec.get(m) or (270.0 if m == "ino" else 90.0)
        tot_rem_s += rem * ms
        rows.append((f"{task}/{tgt}/{cell.parent.name}/{cell.name}", done, len(failed), ms, rem * ms,
                     "running" if active else ("done" if rem == 0 else "idle"), failed[:3]))
    if not rows:
        print(f"no runs found under {root}/")
        return
    print(f"{'cell':52s} {'done':>9s} {'fail':>4s} {'s/img':>6s} {'remain':>8s}  state")
    for name, done, nf, ms, rs, st, f in rows:
        print(f"{name:52s} {done:4d}/{a.n_expect:<4d} {nf:4d} {ms:6.0f} {rs / 3600:7.1f}h  {st}"
              + (f"  failed: {', '.join(f)}" if f else ""))
    n_done = sum(r[1] for r in rows)
    print(f"\n{len(rows)} cells found, {n_done} images done. Remaining compute (cells found only): "
          f"{tot_rem_s / 3600:.1f} GPU-h, about {tot_rem_s / 3600 / max(a.workers, 1):.1f} h with {a.workers} worker(s).")
    print("Note: cells that have not started yet are not listed; the full grid has 24 cells per seed.")


if __name__ == "__main__":
    main()
