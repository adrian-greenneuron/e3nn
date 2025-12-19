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

## What This Does

The DGX Spark uses NVIDIA's Blackwell architecture (GB10, sm_121) which requires special handling:

1. **Triton Nightly**: NGC's bundled Triton is too old for sm_121. We install Triton nightly from PyTorch's cu128 index.

2. **TORCH_CUDA_ARCH_LIST**: Set to `12.0` to avoid sm_121 parsing bugs in some CUDA tools.

## Configuration

| Component | Version |
|-----------|---------|
| Base Image | `nvcr.io/nvidia/pytorch:25.01-py3` |
| CUDA | 12.8 |
| PyTorch | 2.6.0 |
| e3nn | 0.5.9 |
| Triton | Nightly (cu128) |

## Test Results

All core e3nn functionality works on Blackwell:

| Test | Status |
|------|--------|
| Spherical Harmonics (GPU) | ✅ |
| Tensor Product (GPU) | ✅ |
| Linear Layer (GPU) | ✅ |
| Pytest suite | 219/220 passed |

The single failing test (`test_input_weights_jit`) is a `torch.compile` edge case with dynamic weights—see details below.

## Failing Test: `test_input_weights_jit`

**Location:** `tests/o3/tensor_product_test.py:368`

**Root Cause:** The test uses `torch.compile` with TorchInductor backend to compile a `FullyConnectedTensorProduct` with dynamic input weights. The Inductor backend generates Triton kernels, and some edge cases with dynamic weight shapes aren't fully optimized for sm_121 (Blackwell) yet.

**Error Chain:**
```
test_input_weights_jit → assert_torch_compile() → torch.compile(inductor) → Triton kernel generation fails
```

**Fix:** Set e3nn to use `script` or `eager` mode instead of `inductor`:

```python
import e3nn

# Option 1: Use TorchScript (recommended - still fast, fully compatible)
e3nn.set_optimization_defaults(jit_mode="script")

# Option 2: Use eager mode (no JIT, always works)
e3nn.set_optimization_defaults(jit_mode="eager")
```

**Impact:** This only affects code that explicitly uses `torch.compile` with `inductor` mode on tensor products with dynamic input weights. Normal e3nn usage is unaffected.

**Expected Resolution:** This will be fixed as PyTorch's Inductor backend matures for Blackwell. Monitor PyTorch releases for updates.

## Troubleshooting

### "compute_121 is not recognized"
The Dockerfile sets `TORCH_CUDA_ARCH_LIST="12.0"` to work around this. If you see this error, ensure you're using the built image.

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
| `Dockerfile` | Container with Triton nightly for Blackwell |
| `build.sh` | Build script |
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
- [OpenFold3-DGX-Spark](https://github.com/adrian-greenneuron/openfold3-DGX-Spark) - Source of Triton fix
- [NGC PyTorch Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)
