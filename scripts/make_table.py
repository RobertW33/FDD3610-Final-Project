#!/usr/bin/env python
"""Aggregate per-image results into the Table 3 layout.

Writes to results/:
  per_image_metrics.csv                every image, configuration and seed
  table3_reproduced.tex / .md          mean (+- std over images) for the main seed, LPIPS = AlexNet
  table3_lpips_vgg.md                  same with LPIPS(VGG)
  seed_variability.md / .csv           per-cell mean over common images, mean +- std across seeds
  ino_last_iterate.md                  diagnostic: INO final iterate (no early stopping) vs selected
  compute.md                           GPU hours by method, hardware
  table3_reported_vs_reproduced.tex/.md  only if results/table3_reported.yaml exists (CLAUDE.md step 10)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TASKS = [("inpainting", "Inpainting"), ("sr4", "Super-Res")]
TARGETS = [("celebahq", "CelebA"), ("bedroom", "Bedroom"), ("church", "Church")]
ROWS = [("dps", None, "DPS", "In-domain"), ("ino", "celebahq", "Ours", "CelebA"),
        ("ino", "bedroom", "Ours", "Bedroom"), ("ino", "church", "Ours", "Church")]
METRICS = [("psnr", "PSNR", 2), ("lpips_alex", "LPIPS", 2), ("ssim", "SSIM", 2)]


def collect(runs: Path) -> pd.DataFrame:
    recs = []
    for task, _ in TASKS:
        for tgt, _ in TARGETS:
            for p in (runs / task / tgt).glob("*_*/seed*/per_image/*.json"):
                r = json.loads(p.read_text())
                r.pop("info_topk_iters", None)
                recs.append(r)
    if not recs:
        raise SystemExit(f"no per-image results under {runs}/")
    return pd.DataFrame(recs)


def cell_df(df, task, tgt, method, prior, seed=None):
    pr = tgt if prior is None else prior
    d = df[(df.task == task) & (df.target == tgt) & (df.method == method) & (df.prior == pr)]
    if seed is not None:
        d = d[d.seed == seed]
    return d


def fmt(v, nd):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def main_table(df, seed, metric_keys, with_std=True):
    out = {}
    for task, _ in TASKS:
        for m, pr, _, _ in ROWS:
            for tgt, _ in TARGETS:
                d = cell_df(df, task, tgt, m, pr, seed)
                for k in metric_keys:
                    out[(task, m, pr, tgt, k)] = (d[k].mean() if len(d) else np.nan,
                                                  d[k].std(ddof=1) if len(d) > 1 else np.nan, len(d))
    return out


def write_tex(path, tab, metric_list, caption, std=True):
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{" + caption + "}",
         r"\begin{tabular}{ll l" + " ccc" * 3 + "}", r"\toprule",
         r"Task & Method & Model & " + " & ".join(
             r"\multicolumn{3}{c}{" + n + "}" for _, n in TARGETS) + r" \\",
         r" & & & " + " & ".join(["PSNR$\\uparrow$ & LPIPS$\\downarrow$ & SSIM$\\uparrow$"] * 3) + r" \\",
         r"\midrule"]
    for ti, (task, tname) in enumerate(TASKS):
        for ri, (m, pr, mname, model) in enumerate(ROWS):
            cells = []
            for tgt, _ in TARGETS:
                for k, _, nd in metric_list:
                    mu, sd, n = tab[(task, m, pr, tgt, k)]
                    s = fmt(mu, nd)
                    if std and n > 1:
                        s += r"{\tiny$\pm$" + fmt(sd, nd) + "}"
                    cells.append(s)
            first = (r"\multirow{4}{*}{" + tname + "}") if ri == 0 else ""
            meth = mname if ri < 2 else ""
            if ri == 1:
                meth = r"\multirow{3}{*}{Ours}"
            L.append(f"{first} & {meth} & {model} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule" if ti == 0 else r"\bottomrule")
    L += [r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(L) + "\n")


def write_md(path, tab, metric_list, title, std=True):
    hdr = "| Task | Method | Model | " + " | ".join(
        f"{tn} {mn}" for _, tn in TARGETS for _, mn, _ in metric_list) + " | n |"
    L = [f"# {title}", "", hdr, "|" + "---|" * (4 + 3 * len(metric_list))]
    for task, tname in TASKS:
        for m, pr, mname, model in ROWS:
            cells, ns = [], []
            for tgt, _ in TARGETS:
                for k, _, nd in metric_list:
                    mu, sd, n = tab[(task, m, pr, tgt, k)]
                    nd2 = nd + 1 if k != "psnr" else nd
                    cells.append(fmt(mu, nd2) + (f" ± {fmt(sd, nd2)}" if std and n > 1 else ""))
                ns.append(str(tab[(task, m, pr, tgt, metric_list[0][0])][2]))
            L.append(f"| {tname} | {mname} | {model} | " + " | ".join(cells) + f" | {'/'.join(ns)} |")
    path.write_text("\n".join(L) + "\n")


def seed_variability(df, out_dir):
    rows = []
    for task, _ in TASKS:
        for tgt, _ in TARGETS:
            for m, pr, mname, model in ROWS:
                d = cell_df(df, task, tgt, m, pr)
                seeds = sorted(d.seed.unique())
                if len(seeds) < 2:
                    continue
                common = set.intersection(*[set(d[d.seed == s].id) for s in seeds])
                if not common:
                    continue
                dc = d[d.id.isin(common)]
                per_seed = dc.groupby("seed")[["psnr", "lpips_alex", "ssim"]].mean()
                rows.append({"task": task, "target": tgt, "method": mname, "model": model,
                             "n_seeds": len(seeds), "n_common_images": len(common),
                             **{f"{k}_mean": per_seed[k].mean() for k in per_seed},
                             **{f"{k}_std_over_seeds": per_seed[k].std(ddof=1) for k in per_seed}})
    if not rows:
        return
    sv = pd.DataFrame(rows)
    sv.to_csv(out_dir / "seed_variability.csv", index=False)
    L = ["# Seed variability (mean over the images common to all seeds; std across seed means)", "",
         "| Task | Target | Method | Model | seeds | images | PSNR | LPIPS(alex) | SSIM |", "|" + "---|" * 9]
    for r in rows:
        L.append(f"| {r['task']} | {r['target']} | {r['method']} | {r['model']} | {r['n_seeds']} | "
                 f"{r['n_common_images']} | {r['psnr_mean']:.2f} ± {r['psnr_std_over_seeds']:.2f} | "
                 f"{r['lpips_alex_mean']:.3f} ± {r['lpips_alex_std_over_seeds']:.3f} | "
                 f"{r['ssim_mean']:.3f} ± {r['ssim_std_over_seeds']:.3f} |")
    (out_dir / "seed_variability.md").write_text("\n".join(L) + "\n")


def ino_diag(df, seed, out_dir):
    d = df[(df.method == "ino") & (df.seed == seed)]
    if d.empty or "last_psnr" not in d:
        return
    g = d.groupby(["task", "target", "prior"]).agg(
        n=("psnr", "size"), psnr_sel=("psnr", "mean"), psnr_last=("last_psnr", "mean"),
        lpips_sel=("lpips_alex", "mean"), lpips_last=("last_lpips_alex", "mean"),
        sel_iter_mean=("info_selected_iter", "mean"), sel_iter_min=("info_selected_iter", "min"),
        sec_per_img=("seconds_total", "mean")).reset_index()
    L = ["# INO diagnostic: HOLDOUTTOPK-selected iterate vs final iterate (seed %d)" % seed, "",
         "| task | target | prior | n | PSNR sel | PSNR last | LPIPS sel | LPIPS last | mean sel. iter | min sel. iter | s/img |",
         "|" + "---|" * 11]
    for _, r in g.iterrows():
        L.append(f"| {r.task} | {r.target} | {r.prior} | {r.n} | {r.psnr_sel:.2f} | {r.psnr_last:.2f} | "
                 f"{r.lpips_sel:.3f} | {r.lpips_last:.3f} | {r.sel_iter_mean:.0f} | {r.sel_iter_min:.0f} | {r.sec_per_img:.0f} |")
    (out_dir / "ino_last_iterate.md").write_text("\n".join(L) + "\n")


def compute_md(df, runs, out_dir):
    gpus = set()
    for p in runs.glob("*/*/*_*/seed*/meta_*.json"):
        try:
            e = json.loads(p.read_text())["env"]
            gpus.add(f"{e.get('gpu')} (driver {e.get('driver')})")
        except Exception:
            pass
    g = df.groupby("method").seconds_total.agg(["count", "mean", "sum"])
    L = ["# Compute used", "", "| method | images | s/image | GPU-hours |", "|---|---|---|---|"]
    for m, r in g.iterrows():
        L.append(f"| {m} | {int(r['count'])} | {r['mean']:.0f} | {r['sum'] / 3600:.1f} |")
    L += ["", f"Total: {df.seconds_total.sum() / 3600:.1f} GPU-hours (wall time per image, excludes model loading).",
          "", "Hardware: " + "; ".join(sorted(gpus))]
    (out_dir / "compute.md").write_text("\n".join(L) + "\n")


def reported_vs(tab, reported_path, out_dir):
    rep = yaml.safe_load(reported_path.read_text())
    L = ["| Task | Method | Model | Row | " + " | ".join(f"{tn} {mn}" for _, tn in TARGETS for _, mn, _ in METRICS) + " |",
         "|" + "---|" * 13]
    T = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Table 3: reported (paper) vs.\ reproduced, and delta = reproduced $-$ reported.}",
         r"\begin{tabular}{llll" + " ccc" * 3 + "}", r"\toprule",
         r"Task & Method & Model & & " + " & ".join(r"\multicolumn{3}{c}{" + n + "}" for _, n in TARGETS) + r" \\",
         r" & & & & " + " & ".join(["PSNR & LPIPS & SSIM"] * 3) + r" \\", r"\midrule"]
    for task, tname in TASKS:
        for m, pr, mname, model in ROWS:
            key = f"{task}/{mname}/{model}"
            rv, pv, dv = [], [], []
            for tgt, _ in TARGETS:
                for k, _, nd in METRICS:
                    r = rep.get(key, {}).get(tgt, {}).get(k)
                    p = tab[(task, m, pr, tgt, k)][0]
                    rv.append(fmt(r, nd) if r is not None else "--")
                    pv.append(fmt(p, nd))
                    dv.append(fmt(p - r, nd) if r is not None and not np.isnan(p) else "--")
            for lab, vals in [("reported", rv), ("reproduced", pv), ("delta", dv)]:
                L.append(f"| {tname} | {mname} | {model} | {lab} | " + " | ".join(vals) + " |")
                T.append(f"{tname} & {mname} & {model} & {lab} & " + " & ".join(vals) + r" \\")
            T.append(r"\addlinespace")
        T.append(r"\midrule")
    T[-1] = r"\bottomrule"
    T += [r"\end{tabular}", r"\end{table*}"]
    (out_dir / "table3_reported_vs_reproduced.md").write_text("\n".join(L) + "\n")
    (out_dir / "table3_reported_vs_reproduced.tex").write_text("\n".join(T) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--main-seed", type=int, default=0)
    ap.add_argument("--reported", default="results/table3_reported.yaml")
    a = ap.parse_args()
    runs, out = Path(a.runs_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(runs)
    df.sort_values(["task", "target", "method", "prior", "seed", "index"]).to_csv(out / "per_image_metrics.csv", index=False)
    keys = ["psnr", "lpips_alex", "lpips_vgg", "ssim"]
    tab = main_table(df, a.main_seed, keys)
    cap = (f"Reproduced Table 3 (seed {a.main_seed}): mean over test images with std over images; "
           "LPIPS uses AlexNet. PSNR/SSIM on [0,1] uint8 images.")
    write_tex(out / "table3_reproduced.tex", tab, METRICS, cap)
    write_md(out / "table3_reproduced.md", tab, METRICS, "Reproduced Table 3 (LPIPS AlexNet), mean ± std over images")
    write_md(out / "table3_lpips_vgg.md", tab, [("psnr", "PSNR", 2), ("lpips_vgg", "LPIPS-VGG", 2), ("ssim", "SSIM", 2)],
             "Reproduced Table 3 with LPIPS(VGG), mean ± std over images")
    seed_variability(df, out)
    ino_diag(df, a.main_seed, out)
    compute_md(df, runs, out)
    rp = Path(a.reported)
    if rp.exists():
        reported_vs(tab, rp, out)
        print(f"wrote reported-vs-reproduced tables using {rp}")
    else:
        print(f"{rp} not found: skipped the reported-vs-reproduced table (added at CLAUDE.md step 10)")
    print(f"wrote results to {out}/ ({len(df)} image results)")
    print((out / "table3_reproduced.md").read_text())


if __name__ == "__main__":
    main()
