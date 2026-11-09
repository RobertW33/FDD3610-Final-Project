# External access log

Every external resource accessed for this reproduction (URL or model/dataset ID, date, purpose).

| Date | Resource | Purpose |
|---|---|---|
| 2026-11-09 | Docker Hub `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` (pulled at image build, by the human) | CUDA/cuDNN base image |
| 2026-11-09 | github.com/conda-forge/miniforge release `24.3.0-0` (image build) | conda installer |
| 2026-11-09 | conda-forge channel; PyPI; download.pytorch.org/whl/cu121 (image build) | packages pinned in `environment.yml` |
| 2026-11-09 | nodejs.org `v20.14.0`; npm `@anthropic-ai/claude-code` (image build, optional) | agent CLI inside the container (not used by the experiments) |
