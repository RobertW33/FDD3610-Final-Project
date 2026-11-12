"""Shared utilities: config loading, seeding, logging and run metadata."""
from __future__ import annotations

import copy
import json
import logging
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- config
def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def load_config(paths=None, overrides=None) -> dict:
    """Load configs/default.yaml, then layer extra YAML files and `key.sub=value` overrides."""
    with open(REPO_ROOT / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)
    for p in paths or []:
        with open(p) as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        _set_dotted(cfg, key.strip(), yaml.safe_load(val))
    return cfg


# ----------------------------------------------------------------- seeding
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch (CPU+CUDA) and enable deterministic kernels where practical."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def image_seed(global_seed: int, image_index: int, stream: str) -> int:
    """Deterministic per-image seed for a named random stream.

    Streams keep the measurement (mask, noise) separate from the algorithm's
    randomness (initial noise, fit/holdout split, DPS noise), so all methods in
    one seed see the same measurement and any image can be rerun on its own.
    """
    stream_id = {"measurement": 0, "algorithm": 1}[stream]
    ss = np.random.SeedSequence([int(global_seed), int(image_index), stream_id])
    return int(ss.generate_state(1, dtype=np.uint64)[0] % (2**63 - 1))


def torch_generator(seed: int, device="cpu"):
    import torch

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


# ----------------------------------------------------------------- logging
def get_logger(log_file: Path | None = None, name: str = "repro") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ----------------------------------------------------------------- metadata
def _cmd(args):
    try:
        return subprocess.check_output(args, cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def git_info() -> dict:
    status = _cmd(["git", "status", "--porcelain", "--untracked-files=no"])
    return {"commit": _cmd(["git", "rev-parse", "HEAD"]), "dirty": bool(status)}


def env_info() -> dict:
    import torch

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
    for mod in ["diffusers", "numpy", "lpips", "skimage", "PIL"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    smi = _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    info["driver"] = smi.splitlines()[0] if smi else None
    info["hostname"] = platform.node()
    return info


def write_run_metadata(run_dir: Path, cfg: dict, extra: dict | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    meta = {"git": git_info(), "env": env_info(), "argv": sys.argv}
    if extra:
        meta.update(extra)
    # keep a history: one metadata file per (re)start of the run
    hist = sorted(run_dir.glob("meta_*.json"))
    with open(run_dir / f"meta_{len(hist):03d}.json", "w") as f:
        json.dump(meta, f, indent=2)


def deepcopy(x):
    return copy.deepcopy(x)
