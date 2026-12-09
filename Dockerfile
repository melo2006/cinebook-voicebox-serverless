# syntax=docker/dockerfile:1
#
# CineBook VoiceBox — RunPod Serverless worker image (Chatterbox VC only).
#
# Slimmed from the pod image in ~/workspace/voicebox-gpu: that image carries
# TWO venvs (Seed-VC + Chatterbox) because the pod ran both engines. The
# serverless lane is Chatterbox-only, so only its venv is built here:
#   chatterbox-tts : torch==2.6.0 / torchaudio==2.6.0 (cu124)
# pulled in by LAION chatterbox-voice-conversion (`pip install -e .`).
#
# The image contains code and PUBLIC model weights only. No person's voice
# reference is baked in: the target-voice sample travels with each job (see
# handler.py) and is cached per-worker, so the image stays safe to publish
# and the lane never depends on the old pod or its volume.
#
# Base: CUDA 12.4 runtime (not devel — the pip wheels are prebuilt and
# bundle their own CUDA runtime; the host supplies the NVIDIA driver).

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ARG CHATTERBOX_REPO=https://github.com/LAION-AI/chatterbox-voice-conversion.git
ARG CHATTERBOX_REF=main

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CHATTERBOX_HOME=/opt/chatterbox-vc \
    CHATTERBOX_PYTHON=/opt/venvs/chatterbox/bin/python \
    HF_HOME=/opt/hf-cache \
    VOICEBOX_WORK=/tmp/voicebox

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        curl \
        ca-certificates \
        python3 \
        python3-venv \
        python3-dev \
        build-essential \
        libsndfile1 \
        sox \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Chatterbox VC venv — torch 2.6.0 (cu124) pinned first (as the pod image),
# then the LAION repo, then the RunPod serverless SDK.
# ---------------------------------------------------------------------------
RUN git clone --depth 1 --branch ${CHATTERBOX_REF} ${CHATTERBOX_REPO} /opt/chatterbox-vc \
    && python3 -m venv /opt/venvs/chatterbox \
    && /opt/venvs/chatterbox/bin/pip install --upgrade pip \
    && /opt/venvs/chatterbox/bin/pip install \
        torch==2.6.0 torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu124 \
    && cd /opt/chatterbox-vc && /opt/venvs/chatterbox/bin/pip install -e . \
    && /opt/venvs/chatterbox/bin/pip install runpod

# ---------------------------------------------------------------------------
# Bake the model weights (~1.5 GB, ResembleAI/chatterbox on HuggingFace)
# into the image so a cold worker never downloads them at job time.
# ---------------------------------------------------------------------------
RUN /opt/venvs/chatterbox/bin/python -c \
    "from huggingface_hub import snapshot_download; \
     snapshot_download('ResembleAI/chatterbox'); \
     print('weights baked')"

# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
COPY handler.py /opt/voicebox/handler.py
WORKDIR /opt/voicebox
RUN /opt/venvs/chatterbox/bin/python /opt/voicebox/handler.py --selftest

CMD ["/opt/venvs/chatterbox/bin/python", "-u", "/opt/voicebox/handler.py"]
