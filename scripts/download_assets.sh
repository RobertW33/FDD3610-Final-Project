#!/usr/bin/env bash
# download_assets.sh: download the three DDPM checkpoints (pinned revisions), the LPIPS backbones,
# and the datasets; verify SHA-256 hashes; build the 100-image test splits.
#
# Usage:   scripts/download_assets.sh
#          DATASETS="celebahq church" scripts/download_assets.sh   # subset
# Runtime: about 2-5 min on a fast connection (3 x 455 MB checkpoints, 195 MB CelebA-HQ val parquet,
#          2 x ~5 MB LSUN val LMDBs, 0.8 GB torchvision AlexNet/VGG16 weights). Needs ~2 GB of disk. No GPU.
# Outputs: checkpoints + CelebA-HQ parquet in the HF cache ($HF_HOME), LSUN zips in data/raw/,
#          test PNGs in data/test_images/<dataset>/, split lists + hashes in data/splits/ (committed).
#          Log: runs/logs/download_assets_<ts>.log
# The split lists are checked against the committed ones; the run stops if they differ, and also
# if a downloaded file's SHA-256 differs from the one recorded in data/splits/sources.json.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

DATASETS=${DATASETS:-"celebahq bedroom church"}
LOG="runs/logs/download_assets_$(timestamp).log"
exec > >(tee -a "$LOG") 2>&1
activate_env
[[ -n "${HF_TOKEN:-}" ]] || echo "note: HF_TOKEN not set; public downloads are anonymous"

# keep the committed hash record to verify against
EXPECTED=""
if [[ -f data/splits/sources.json ]]; then
  EXPECTED="$(mktemp)"; cp data/splits/sources.json "$EXPECTED"
fi

echo "== checkpoints (pinned revisions from configs/default.yaml)"
run python - <<'EOF'
from huggingface_hub import snapshot_download
from src.utils import load_config
for name, c in load_config()["checkpoints"].items():
    p = snapshot_download(c["repo"], revision=c["revision"],
                          allow_patterns=["*.json", "diffusion_pytorch_model.bin"])
    print(f"{name}: {c['repo']}@{c['revision']} -> {p}")
EOF

echo "== LPIPS backbones (torchvision AlexNet / VGG16 ImageNet weights) -> $TORCH_HOME"
run python -c "import lpips; lpips.LPIPS(net='alex', verbose=False); lpips.LPIPS(net='vgg', verbose=False); print('ok')"

echo "== datasets and test splits"
# shellcheck disable=SC2086
run python -m src.data prepare --datasets $DATASETS

if [[ -n "$EXPECTED" && "$DRY_RUN" != "1" ]]; then
  echo "== verifying SHA-256 against committed data/splits/sources.json"
  python - "$EXPECTED" <<'EOF'
import json, sys
old, new = json.load(open(sys.argv[1])), json.load(open("data/splits/sources.json"))
bad = []
for k, v in old.items():
    if k not in new: continue
    if v["sha256"] != new[k]["sha256"]: bad.append(f"{k}: source file hash changed")
    for i, h in v.get("test_png_sha256", {}).items():
        if new[k]["test_png_sha256"].get(i) != h: bad.append(f"{k}/{i}: test PNG hash changed")
if bad:
    print("HASH MISMATCH:\n  " + "\n  ".join(bad[:20])); sys.exit(1)
print("all hashes match")
EOF
fi
echo "done. log: $LOG"
