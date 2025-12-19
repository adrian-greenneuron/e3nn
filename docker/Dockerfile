FROM nvcr.io/nvidia/pytorch:25.01-py3

# =============================================================================
# e3nn for NVIDIA DGX Spark (ARM64 / Grace Blackwell GB10)
# =============================================================================
# Base Image: NGC PyTorch 25.01-py3 (CUDA 12.8, PyTorch 2.6.0)

# Avoid sm_121 parsing issues in some tools
ENV TORCH_CUDA_ARCH_LIST="12.0" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# -----------------------------------------------------------------------------
# Triton Nightly (Required for Blackwell sm_121)
# NGC container's Triton is too old for Blackwell
# -----------------------------------------------------------------------------
RUN pip install --pre triton --index-url https://download.pytorch.org/whl/nightly/cu128 --force-reinstall

# -----------------------------------------------------------------------------
# Install e3nn from local source
# -----------------------------------------------------------------------------
COPY . /e3nn
WORKDIR /e3nn
RUN pip install -e ".[dev]"

# Default command: verify installation
CMD ["python", "-c", "import e3nn; import torch; print(f'e3nn {e3nn.__version__} PyTorch {torch.__version__} CUDA {torch.version.cuda}')"]
