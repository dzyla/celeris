# syntax=docker/dockerfile:1
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Celeris container image: Ubuntu 24.04 with the CUDA 13.0 base layer, Python 3.12, PyTorch 2.15.0 (CUDA 13.2 build:
# the version and build the installer installs with a current NVIDIA driver, install_build.TORCH) and one Celeris wheel.
# The PyTorch wheel carries its own CUDA libraries; the host needs an NVIDIA driver for CUDA 13 (580 or newer) and the
# NVIDIA Container Toolkit (Docker) or `--nv` (Apptainer). GPUs: compute capability 7.5 (Turing) to 12.x (Blackwell).
# The base layer stays CUDA 13.0: its NVIDIA_REQUIRE_CUDA (cuda>=13.0) admits every driver from 580, where a 13.2 base
# would refuse drivers below 595; the wheel's CUDA 13.2 runtime runs on 580 or newer by minor version compatibility.
# PyTorch 2.15 is the first release with the fix for GHSA-v32g-mr63-3j83 (torch.load with weights_only=True).
#
# Build (the build context holds only dist/celeris-*.whl and container/: .dockerignore):
#   python scripts/build_dist.py --out dist         # dist/ then holds this build's sdist and wheel only
#   docker build --build-arg WHEEL=celeris-<version>-py3-none-any.whl -t celeris .
# From an unpacked release zip (no git): `python scripts/build_dist.py` builds the folder as it is (`pip install
# build` first), or the release's wheel from its release page is put into a folder dist/ here.
#
# Run:
#   docker run --rm --gpus all celeris celeris doctor
#   docker run --rm --gpus all -p 127.0.0.1:8765:8765 -v "$PWD":/data \
#       -e CELERIS_CONFIG_DIR=/config -v celeris-config:/config celeris celeris-web --host 0.0.0.0 --accept-license
# The dashboard is then reachable on this computer only (http://127.0.0.1:8765; the login link:
# `docker exec <container> celeris-web --show-password`). From another computer, open an ssh tunnel to this one
# (`ssh -L 8765:127.0.0.1:8765 user@host`) and use http://127.0.0.1:8765 there: the dashboard speaks plain HTTP, so
# its password and session are never sent across a network without the tunnel's encryption.
#
# Apptainer (the image is read-only there; settings go to ~/.config/celeris, Apptainer binds the home folder):
#   apptainer build celeris.sif docker-daemon://celeris:latest
#   apptainer exec --nv celeris.sif celeris doctor
#   apptainer exec --nv celeris.sif celeris-web --accept-license      # 127.0.0.1:8765 on that machine; ssh tunnel
# Another settings folder: --env CELERIS_CONFIG_DIR=/some/folder (with --bind when it is outside the default binds).
#
# Pinned for reproducible builds: the base image by digest, PyTorch by version and index, every other Python package
# by container/constraints-cu132.txt (the tested environment). The Ubuntu packages (python3.12, its venv,
# ca-certificates; gcc, libc6-dev and python3.12-dev: Triton compiles its small C launcher with them when a GPU kernel
# first runs - without them Celeris's own kernels fall back to slower PyTorch code) are not pinned by version: the
# Ubuntu archive keeps only the newest version of a package, so a pin made the build fail at each Ubuntu update; they
# take the current security fixes of Ubuntu 24.04 instead.
# CELERIS_IMAGE_SUFFIX ("" here, -cu126 in the other image) tells `celeris update` which image tag to name.
# No org.opencontainers.image.licenses label: the Celeris License (LICENSE) has no SPDX identifier.
# The second image, container/Dockerfile.cu126 (PyTorch's CUDA 12.6 build, tag -cu126), needs a Linux driver
# 525.60.13 or newer and supports compute capability 5.0 - 9.0.
# Untested cu128 variant for Linux driver 570.26 or newer and compute capability 7.5 - 12.0 (Blackwell included):
#   PyTorch 2.11.0, CUDA 12.8 build (Python packages other than PyTorch unpinned)
#     --build-arg CUDA_BASE=nvidia/cuda:12.8.1-base-ubuntu24.04 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128
#     --build-arg TORCH=torch==2.11.0+cu128 --build-arg CONSTRAINTS=
ARG CUDA_BASE=nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
FROM ${CUDA_BASE}
LABEL org.opencontainers.image.source="https://github.com/dzyla/celeris" \
      org.opencontainers.image.description="Celeris: GPU cryo-EM processing, from movies to 2D classes, 3D maps and atomic models"
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132
ARG TORCH=torch==2.15.0+cu132
ARG CONSTRAINTS=constraints-cu132.txt
ARG WHEEL
ARG IMAGE_SUFFIX=
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
ENV CELERIS_IMAGE_SUFFIX=${IMAGE_SUFFIX}
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev gcc libc6-dev ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/celeris
ENV PATH=/opt/celeris/bin:$PATH
COPY container/ /tmp/container/
RUN c=""; if [ -n "${CONSTRAINTS}" ]; then c="-c /tmp/container/${CONSTRAINTS}"; fi \
 && pip install $c "${TORCH}" --index-url "${TORCH_INDEX}"
RUN case "${WHEEL}" in celeris-*-py3-none-any.whl) ;; \
      *) echo "--build-arg WHEEL=celeris-<version>-py3-none-any.whl (a file in dist/) is required" >&2; exit 1 ;; esac
COPY dist/${WHEEL} /tmp/
RUN c=""; if [ -n "${CONSTRAINTS}" ]; then c="-c /tmp/container/${CONSTRAINTS}"; fi \
 && pip install $c "/tmp/${WHEEL}" && rm -rf "/tmp/${WHEEL}" /tmp/container && mkdir -p /data
WORKDIR /data
EXPOSE 8765
CMD ["celeris", "--help"]
