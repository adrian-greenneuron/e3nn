# e3nn for DGX Spark (Blackwell)

Docker configuration for running e3nn on NVIDIA DGX Spark with Blackwell GPU (sm_120/sm_121).

## Quick Start

```bash
# Build the image
./build.sh

# Run tests
./test.sh

# Interactive shell
docker run --rm --gpus all -it e3nn-blackwell:latest bash
```

## Configuration

| Component | Version |
|-----------|---------|
| Base Image | `nvcr.io/nvidia/pytorch:25.11-py3` |
| CUDA | 13.0 |
| PyTorch | 2.10 |
| e3nn | 0.5.9 |
| Triton | Stock PyPI |

## Environment Variables

The build script supports customization via environment variables:

```bash
# Use a different base image
BASE_IMAGE=nvcr.io/nvidia/pytorch:25.11-py3 ./build.sh

# Custom image name/tag
IMAGE_NAME=my-e3nn IMAGE_TAG=v1.0 ./build.sh
```

## Test Results

All core e3nn functionality works on Blackwell (CUDA 13.0):

| Test | Status |
|------|--------|
| Spherical Harmonics (GPU) | ✅ |
| Tensor Product (GPU) | ✅ |
| Linear Layer (GPU) | ✅ |
| Full pytest suite | 1324 passed |

## Technical Notes

### Blackwell Architecture

The DGX Spark uses NVIDIA's Blackwell architecture (GB10, sm_120/sm_121):

1. **CUDA 13.0**: Native nvrtc support for sm_120/sm_121 - no workarounds needed.
2. **Stock Triton**: PyPI Triton works out of the box with CUDA 13.0.
3. **TORCH_CUDA_ARCH_LIST**: Set to `12.0` to avoid sm_121 parsing edge cases.

### BuildKit

The build script uses Docker BuildKit for:
- Parallel layer builds
- Pip cache mounts (faster rebuilds)
- Better build output

## Troubleshooting

### Slow first run
JIT compilation caches are cold on first run. Subsequent runs will be faster.

### torch.compile issues
If you encounter issues with `torch.compile` (inductor backend), use eager or script mode:
```python
import e3nn
e3nn.set_optimization_defaults(jit_mode="eager")  # or "script"
```

## Files

| File | Description |
|------|-------------|
| `Dockerfile` | Container with Triton for Blackwell |
| `build.sh` | Build script with BuildKit and timing |
| `test.sh` | Test spherical harmonics, tensor products, and pytest |

## Usage Example

```python
import torch
from e3nn import o3

# Spherical harmonics on GPU
x = torch.randn(1000, 3, device='cuda')
sh = o3.spherical_harmonics(3, x, normalize=True)

# Tensor product on GPU
tp = o3.FullTensorProduct('2x0e + 1o', '1o').cuda()
a = torch.randn(100, 5, device='cuda')
b = torch.randn(100, 3, device='cuda')
out = tp(a, b)
```

## References

- [e3nn Documentation](https://docs.e3nn.org/)
- [NGC PyTorch Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)
