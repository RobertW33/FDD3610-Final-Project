# Image for the Table 3 reproduction (Jia et al., arXiv:2601.22443v2).
#
# Build with scripts/build_container.sh (fixed tag), launch with
# scripts/launch_container.sh. The project is bind-mounted at /workspace;
# nothing from the project (and no secret such as HF_TOKEN) is baked in.

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG MINIFORGE_VERSION=24.3.0-0
# Match the host user so files written to /workspace are owned by them.
ARG HOST_UID=1000
ARG HOST_GID=1000
ARG USERNAME=repro
# Install the Claude Code CLI so the agent can keep working inside the container.
ARG INSTALL_CLAUDE_CODE=1
ARG NODE_VERSION=20.14.0

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CONDA_DIR=/opt/conda

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget bzip2 git less procps tmux vim-tiny \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Miniforge (conda-forge only, pinned release).
RUN wget -q "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" -O /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p "${CONDA_DIR}" \
    && rm /tmp/miniforge.sh \
    && "${CONDA_DIR}/bin/conda" clean -afy

# Project environment from the pinned environment.yml.
COPY environment.yml /tmp/environment.yml
RUN "${CONDA_DIR}/bin/conda" env create -f /tmp/environment.yml \
    && "${CONDA_DIR}/bin/conda" clean -afy \
    && mkdir -p /opt/env-locks \
    && "${CONDA_DIR}/bin/conda" list -n repro --explicit > /opt/env-locks/conda-lock.txt \
    && "${CONDA_DIR}/envs/repro/bin/pip" freeze > /opt/env-locks/requirements-lock.txt

# Optional: Node.js (kept outside the repro env) + Claude Code CLI.
RUN if [ "${INSTALL_CLAUDE_CODE}" = "1" ]; then \
        wget -q "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.gz" -O /tmp/node.tar.gz \
        && mkdir -p /opt/node && tar -xzf /tmp/node.tar.gz -C /opt/node --strip-components=1 \
        && rm /tmp/node.tar.gz \
        && export PATH=/opt/node/bin:${PATH} \
        && /opt/node/bin/npm install -g @anthropic-ai/claude-code \
        && /opt/node/bin/npm cache clean --force ; \
    fi

# The repro env is active by default (also for non-login shells).
ENV PATH=/opt/conda/envs/repro/bin:/opt/conda/bin:/opt/node/bin:${PATH} \
    CONDA_DEFAULT_ENV=repro \
    HF_HOME=/cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8

RUN echo ". ${CONDA_DIR}/etc/profile.d/conda.sh && conda activate repro" > /etc/profile.d/10-conda-repro.sh

# Git credentials for HTTPS pushes come from GH_TOKEN/GITHUB_TOKEN at runtime
# (passed through by launch_container.sh); nothing is stored in the image.
RUN git config --system credential.https://github.com.helper \
      '!f() { tok="${GH_TOKEN:-${GITHUB_TOKEN:-}}"; [ -n "$tok" ] || exit 0; echo username=x-access-token; echo "password=$tok"; }; f' \
    && git config --system --add safe.directory /workspace

# Non-root user matching the host UID/GID.
RUN groupadd -g "${HOST_GID}" "${USERNAME}" 2>/dev/null || true \
    && useradd -m -u "${HOST_UID}" -g "${HOST_GID}" -s /bin/bash "${USERNAME}" \
    && mkdir -p /workspace /cache/huggingface \
    && chown "${HOST_UID}:${HOST_GID}" /workspace /cache /cache/huggingface \
    && echo ". /etc/profile.d/10-conda-repro.sh" >> "/home/${USERNAME}/.bashrc"

USER ${USERNAME}
WORKDIR /workspace

CMD ["/bin/bash", "-l"]
