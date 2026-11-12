#!/usr/bin/env python
"""Run one cell of the Table 3 grid: (task, target, method, prior, seed).

Output: <runs_dir>/<task>/<target>/<method>_<prior>/seed<seed>/
  config.yaml            resolved config
  meta_NNN.json          git commit (+dirty flag), env/hardware info, argv (one per (re)start)
  log.txt                log
  per_image/<id>.json    metrics + method info for each finished image (resumability marker)
  metrics.csv            all finished images (rewritten after every image)
  recon/<id>.png         reconstruction (selected iterate for INO)
  recon_last/<id>.png    INO only: final iterate (no early stopping), for diagnostics
  measurement/<id>.png   measurement (SR: nearest-upsampled for display)
  curves/<id>.npz        INO only: fit / holdout MSE per iteration
  failed/<id>.txt        traceback if an image failed

Images that already have per_image/<id>.json are skipped, so the run can be restarted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_image, load_split  # noqa: E402
from src.dps import run_dps  # noqa: E402
from src.metrics import all_metrics, to_uint8  # noqa: E402
from src.noise_opt import run_ino  # noqa: E402
from src.operators import build_operator, measure  # noqa: E402
from src.priors import DDIMGenerator, load_prior  # noqa: E402
from src.utils import (REPO_ROOT, get_logger, image_seed, load_config, set_seed,  # noqa: E402
                       torch_generator, write_run_metadata)

TASKS = ["inpainting", "sr4"]
DATASETS = ["celebahq", "bedroom", "church"]


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--target", required=True, choices=DATASETS)
    ap.add_argument("--method", required=True, choices=["ino", "dps"])
    ap.add_argument("--prior", required=True, choices=DATASETS)
    ap.add_argument("--seed", type=int, default=None, help="global seed (default: config seed)")
    ap.add_argument("--config", nargs="*", default=[], help="extra YAML files layered on configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides", help="key.sub=value overrides")
    ap.add_argument("--n-images", type=int, default=None, help="use only the first N images of the split")
    ap.add_argument("--runs-dir", default=None, help="override paths.runs_dir")
    return ap.parse_args()


def save_png(x, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(x)).save(path)


def main():
    a = parse()
    if a.method == "dps" and a.prior != a.target:
        sys.exit("DPS always uses the in-domain prior (paper Table 3): --prior must equal --target")
    cfg = load_config(a.config, a.overrides)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.runs_dir:
        cfg["paths"]["runs_dir"] = a.runs_dir
    seed = int(cfg["seed"])
    runs_root = Path(cfg["paths"]["runs_dir"])
    if not runs_root.is_absolute():
        runs_root = REPO_ROOT / runs_root
    run_dir = runs_root / a.task / a.target / f"{a.method}_{a.prior}" / f"seed{seed}"
    for sub in ["per_image", "recon", "measurement", "failed"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    log = get_logger(run_dir / "log.txt")

    ids = load_split(cfg, a.target)
    if a.n_images is not None:
        ids = ids[: a.n_images]
    todo = [(i, id_) for i, id_ in enumerate(ids) if not (run_dir / "per_image" / f"{id_}.json").exists()]
    log.info(f"cell task={a.task} target={a.target} method={a.method} prior={a.prior} seed={seed} "
             f"-> {run_dir} | {len(ids) - len(todo)}/{len(ids)} done, {len(todo)} to do")
    if not todo:
        _write_csv(run_dir)
        return 0

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available; refusing to run on CPU")
    device = cfg["device"]
    set_seed(seed, cfg["runtime"]["deterministic"])
    torch.backends.cudnn.allow_tf32 = bool(cfg["runtime"]["allow_tf32_cudnn"])
    write_run_metadata(run_dir, cfg, {"cell": vars(a), "n_images": len(ids)})

    prior = load_prior(a.prior, cfg["checkpoints"], device)
    G = DDIMGenerator(prior, cfg["ddim"]["timesteps"], cfg["ddim"]["eta"], cfg["ddim"]["clip_intermediate_x0"])
    size = cfg["data"]["image_size"]
    n_failed = 0
    for idx, id_ in todo:
        t0 = time.time()
        try:
            x = load_image(cfg, a.target, id_, device)
            ms, als = image_seed(seed, idx, "measurement"), image_seed(seed, idx, "algorithm")
            g_meas = torch_generator(ms)
            op = build_operator(a.task, cfg["measurement"], (3, size, size), g_meas, device)
            y = measure(op, x, cfg["measurement"]["sigma"], g_meas)
            set_seed(als, cfg["runtime"]["deterministic"])
            g_alg = torch_generator(als)
            log.info(f"[{idx + 1}/{len(ids)}] {id_}")
            rec = {"id": id_, "index": idx, "seed": seed, "measurement_seed": ms, "algorithm_seed": als,
                   "task": a.task, "target": a.target, "method": a.method, "prior": a.prior}
            if a.method == "ino":
                x_sel, x_last, info = run_ino(G, op, y, cfg, a.task, g_alg, logger=log)
                curves = info.pop("loss_curves")
                if cfg["ino"]["save_loss_curves"]:
                    (run_dir / "curves").mkdir(exist_ok=True)
                    np.savez_compressed(run_dir / "curves" / f"{id_}.npz", **curves)
                save_png(x_last, run_dir / "recon_last" / f"{id_}.png")
                rec.update({f"last_{k}": v for k, v in all_metrics(x_last, x, cfg["metrics"], device).items()})
            else:
                x_sel, info = run_dps(prior, op, y, cfg, a.task, g_alg, logger=log)
            save_png(x_sel, run_dir / "recon" / f"{id_}.png")
            if cfg["runtime"]["save_measurement_png"]:
                disp = op.upsample_for_display(y) if hasattr(op, "upsample_for_display") else y
                save_png(disp, run_dir / "measurement" / f"{id_}.png")
            rec.update(all_metrics(x_sel, x, cfg["metrics"], device))
            rec.update({f"info_{k}": v for k, v in info.items()})
            rec["seconds_total"] = time.time() - t0
            rec["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
            (run_dir / "per_image" / f"{id_}.json").write_text(json.dumps(rec, indent=1, default=float))
            log.info(f"  -> PSNR {rec['psnr']:.2f}  SSIM {rec['ssim']:.4f}  LPIPS(alex) {rec['lpips_alex']:.4f}  "
                     f"LPIPS(vgg) {rec['lpips_vgg']:.4f}  ({rec['seconds_total']:.0f}s)")
            fail = run_dir / "failed" / f"{id_}.txt"
            if fail.exists():
                fail.unlink()
        except Exception:
            n_failed += 1
            tb = traceback.format_exc()
            (run_dir / "failed" / f"{id_}.txt").write_text(tb)
            log.error(f"image {id_} FAILED:\n{tb}")
            if isinstance(sys.exc_info()[1], torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
        _write_csv(run_dir)
    log.info(f"finished cell: {n_failed} failed")
    return 1 if n_failed else 0


def _write_csv(run_dir: Path):
    rows = [json.loads(p.read_text()) for p in sorted((run_dir / "per_image").glob("*.json"))]
    if rows:
        df = pd.DataFrame(rows).drop(columns=[c for c in ["info_topk_iters"] if c in rows[0]], errors="ignore")
        df.sort_values("index").to_csv(run_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())
