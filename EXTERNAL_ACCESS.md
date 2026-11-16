# External access log

Every external resource accessed for this reproduction (URL or model/dataset ID, date, purpose).

| Date | Resource | Purpose |
|---|---|---|
| 2026-11-09 | Docker Hub `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` (pulled at image build, by the human) | CUDA/cuDNN base image |
| 2026-11-09 | github.com/conda-forge/miniforge release `24.3.0-0` (image build) | conda installer |
| 2026-11-09 | conda-forge channel; PyPI; download.pytorch.org/whl/cu121 (image build) | packages pinned in `environment.yml` |
| 2026-11-09 | nodejs.org `v20.14.0`; npm `@anthropic-ai/claude-code` (image build, optional) | agent CLI inside the container (not used by the experiments) |
| 2026-11-12 | https://arxiv.org/pdf/2010.02502 (DDIM, Song et al. 2021) → `references/` | DDIM update (Eq. 12), η, timestep sub-sequence conventions (App. C.1, D.2) |
| 2026-11-12 | https://arxiv.org/pdf/2209.14687 (DPS, Chung et al. 2023) → `references/` | DPS Algorithm 1, step size ζ′ (footnote 5, App. C.2/D.1), operator definitions (App. B) |
| 2026-11-12 | https://arxiv.org/pdf/2006.11239 (DDPM, Ho et al. 2020) → `references/` | DDPM sampler, dataset preparation of the checkpoints (App. B) |
| 2026-11-12 | https://arxiv.org/pdf/2405.16749 (DMPlug, Wang et al. 2024) → `references/` | Downloaded for the general idea of initial-noise optimisation; not used to fill any detail of the authors' method |
| 2026-11-12 | https://arxiv.org/pdf/1801.03924 (LPIPS, Zhang et al. 2018) → `references/` | LPIPS metric definition and backbone variants |
| 2026-11-12 | HF Hub API `model_info` / `dataset_info` for `google/ddpm-{celebahq,bedroom,church}-256`, `korexyz/celeba-hq-256x256` | Pin commit SHAs; list files |
| 2026-11-12 | HF model `google/ddpm-celebahq-256` @ `cd5c944777ea2668051904ead6cc120739b86c4d` | Pretrained prior (paper App. C.12) |
| 2026-11-12 | HF model `google/ddpm-bedroom-256` @ `d6ccd889ac8a4c072ae35e63fed664718cdaa060` | Pretrained prior (paper App. C.12) |
| 2026-11-12 | HF model `google/ddpm-church-256` @ `5a1118b5a35e744d59a4215a8c72a4d7619b9e04` | Pretrained prior (paper App. C.12) |
| 2026-11-12 | HF dataset `korexyz/celeba-hq-256x256` @ `42078a1fb27b6079eaab8cf453efd3d79a8b7bda`, file `data/validation-00000-of-00001.parquet` (SHA-256 in `data/splits/sources.json`) | CelebA-HQ 256 test images |
| 2026-11-12 | http://dl.yf.io/lsun/scenes/bedroom_val_lmdb.zip (official LSUN) | LSUN Bedroom validation images |
| 2026-11-12 | http://dl.yf.io/lsun/scenes/church_outdoor_val_lmdb.zip (official LSUN) | LSUN Church validation images |
| 2026-11-12 | https://download.pytorch.org/models/alexnet-owt-7be5be79.pth, vgg16-397923af.pth (fetched by `lpips`/torchvision) | LPIPS backbones |

No web searches were made. No code repositories (the authors', DPS, DMPlug or others) were accessed.
