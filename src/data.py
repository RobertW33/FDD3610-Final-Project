"""Dataset download, deterministic test-split selection and preprocessing.

Test images (ASSUMPTION #11, #12):
  * CelebA-HQ: validation split of the HF dataset `korexyz/celeba-hq-256x256` (already 256x256).
  * LSUN Bedroom / Church: official LSUN validation LMDBs (300 images each, not used in training).
  * 100 images per dataset drawn without replacement with numpy.random.default_rng(split_seed + k).
  * Preprocessing: RGB, resize so the short side is 256 (PIL bicubic, only if needed),
    center crop to 256x256, stored as PNG; tensors are mapped to [-1, 1].

Run `python -m src.data prepare` (called by scripts/download_assets.sh).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .utils import REPO_ROOT, load_config

DATASETS = ["celebahq", "bedroom", "church"]
DATASET_OFFSET = {"celebahq": 0, "bedroom": 1, "church": 2}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    if s != size:
        scale = size / s
        img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
        w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def _select(ids, n, seed):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=n, replace=False)
    return [ids[i] for i in pick]


def _celebahq_candidates(cfg):
    from huggingface_hub import hf_hub_download
    import pandas as pd

    d = cfg["data"]["datasets"]["celebahq"]
    path = Path(hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"]))
    df = pd.read_parquet(path)
    col = "image" if "image" in df.columns else df.columns[0]
    ids = [f"celebahq_val_{i:04d}" for i in range(len(df))]

    def get(i):
        v = df.iloc[i][col]
        b = v["bytes"] if isinstance(v, dict) else v
        return Image.open(io.BytesIO(b))

    src = {"kind": "hf_dataset", "repo": d["repo"], "revision": d["revision"], "file": d["file"],
           "sha256": sha256(path), "n_candidates": len(df), "columns": list(df.columns)}
    return ids, lambda id_: get(int(id_.rsplit("_", 1)[1])), src


def _lsun_candidates(cfg, name):
    import lmdb

    d = cfg["data"]["datasets"][name]
    raw = REPO_ROOT / cfg["paths"]["data_dir"] / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / Path(d["url"]).name
    if not zpath.exists():
        print(f"downloading {d['url']}")
        tmp = zpath.with_suffix(".part")
        urllib.request.urlretrieve(d["url"], tmp)
        tmp.rename(zpath)
    out = raw / zpath.stem
    if not out.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw)
    lmdb_dir = next(p.parent for p in raw.rglob("data.mdb") if zpath.stem in str(p))
    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False)
    with env.begin() as txn:
        keys = sorted(k.decode() for k, _ in txn.cursor())

    def get(id_):
        with env.begin() as txn:
            return Image.open(io.BytesIO(txn.get(id_.split(f"{name}_val_", 1)[1].encode())))

    ids = [f"{name}_val_{k}" for k in keys]
    src = {"kind": "lsun_lmdb", "url": d["url"], "sha256": sha256(zpath), "n_candidates": len(keys)}
    return ids, get, src


def prepare(cfg, datasets=DATASETS):
    size = cfg["data"]["image_size"]
    n = cfg["data"]["n_test"]
    splits = REPO_ROOT / cfg["paths"]["splits_dir"]
    splits.mkdir(parents=True, exist_ok=True)
    src_file = splits / "sources.json"
    sources = json.loads(src_file.read_text()) if src_file.exists() else {}
    for name in datasets:
        if name == "celebahq":
            ids, get, src = _celebahq_candidates(cfg)
        else:
            ids, get, src = _lsun_candidates(cfg, name)
        seed = cfg["data"]["split_seed"] + DATASET_OFFSET[name]
        sel = _select(ids, n, seed)
        split_path = splits / f"{name}_test{n}.txt"
        if split_path.exists():
            old = split_path.read_text().split()
            if old != sel:
                raise RuntimeError(f"{split_path} exists and differs from the seeded selection")
        split_path.write_text("\n".join(sel) + "\n")
        img_dir = REPO_ROOT / cfg["paths"]["data_dir"] / "test_images" / name
        img_dir.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for id_ in sel:
            p = img_dir / f"{id_}.png"
            if not p.exists():
                preprocess(get(id_), size).save(p)
            hashes[id_] = sha256(p)
        src.update({"split_seed": seed, "n_test": n, "preprocess": cfg["data"]["resize"],
                    "test_png_sha256": hashes})
        sources[name] = src
        print(f"{name}: {len(sel)} test images -> {img_dir}")
    src_file.write_text(json.dumps(sources, indent=2) + "\n")


def load_split(cfg, name) -> list[str]:
    p = REPO_ROOT / cfg["paths"]["splits_dir"] / f"{name}_test{cfg['data']['n_test']}.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/download_assets.sh first")
    return p.read_text().split()


def load_image(cfg, name, id_, device="cpu") -> torch.Tensor:
    p = REPO_ROOT / cfg["paths"]["data_dir"] / "test_images" / name / f"{id_}.png"
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare"])
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--config", nargs="*", default=[])
    a = ap.parse_args()
    prepare(load_config(a.config), a.datasets)


if __name__ == "__main__":
    main()
