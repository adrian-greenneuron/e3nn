# syntax=docker/dockerfile:1
# =============================================================================
# e3nn for NVIDIA DGX Spark (Grace Blackwell GB10) - CUDA 13
# =============================================================================
# Base: NGC PyTorch 25.11-py3 (CUDA 13.0, PyTorch 2.10)
# Native Blackwell nvrtc sm_120/sm_121 support included.
# =============================================================================

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.11-py3
FROM ${BASE_IMAGE}

LABEL maintainer="e3nn contributors"
LABEL description="e3nn for DGX Spark (Blackwell sm_120/sm_121)"
LABEL cuda.version="13.0"
LABEL pytorch.version="2.10"

# Avoid sm_121 parsing issues in some tools
ENV TORCH_CUDA_ARCH_LIST="12.0" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# -----------------------------------------------------------------------------
# Install Triton (stock PyPI - CUDA 13 has native Blackwell support)
# -----------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install triton

# -----------------------------------------------------------------------------
# Install e3nn from local source
# -----------------------------------------------------------------------------
COPY . /e3nn
WORKDIR /e3nn

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e ".[dev]"

# Default command: verify installation
CMD ["python", "-c", "import e3nn; import torch; print(f'e3nn {e3nn.__version__} PyTorch {torch.__version__} CUDA {torch.version.cuda}')"]
