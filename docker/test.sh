#!/bin/bash
# =============================================================================
# Test e3nn on DGX Spark (Blackwell)
# =============================================================================
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-e3nn-blackwell}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

echo "============================================="
echo "Testing e3nn on Blackwell GPU"
echo "============================================="

# Pre-flight GPU check
if ! nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not available. Is the NVIDIA driver installed?"
    exit 1
fi

echo "GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo ""

docker run --rm --gpus all --shm-size=8g "$IMAGE_NAME:$IMAGE_TAG" python -c "
import torch
import e3nn
from e3nn import o3

print('=' * 50)
print('e3nn Blackwell (sm_120/sm_121) Test')
print('=' * 50)

# Basic info
print(f'e3nn version: {e3nn.__version__}')
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA version: {torch.version.cuda}')
print(f'CUDA available: {torch.cuda.is_available()}')

if not torch.cuda.is_available():
    print('ERROR: CUDA not available!')
    exit(1)

print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'GPU Arch: {torch.cuda.get_device_capability(0)}')
print()

# Test 1: Spherical Harmonics on GPU
print('Test 1: Spherical Harmonics (GPU)...')
x = torch.randn(1000, 3, device='cuda')
sh = o3.spherical_harmonics(3, x, normalize=True)
print(f'  Input shape: {x.shape}')
print(f'  Output shape: {sh.shape}')
print(f'  ✓ Spherical harmonics passed')
print()

# Test 2: Tensor Product on GPU
print('Test 2: Tensor Product (GPU)...')
irreps_in1 = o3.Irreps('2x0e + 1o')
irreps_in2 = o3.Irreps('1o')
tp = o3.FullTensorProduct(irreps_in1, irreps_in2).cuda()
a = irreps_in1.randn(100, -1).cuda()
b = irreps_in2.randn(100, -1).cuda()
out = tp(a, b)
print(f'  Input shapes: {a.shape}, {b.shape}')
print(f'  Output shape: {out.shape}')
print(f'  ✓ Tensor product passed')
print()

# Test 3: Linear layer
print('Test 3: Linear Layer (GPU)...')
linear = o3.Linear('2x0e + 1o', '3x0e + 2x1o').cuda()
x = torch.randn(50, 5, device='cuda')
y = linear(x)
print(f'  Input shape: {x.shape}')
print(f'  Output shape: {y.shape}')
print(f'  ✓ Linear layer passed')
print()

print('=' * 50)
print('✓ All e3nn tests passed on Blackwell!')
print('=' * 50)
"

echo ""
echo "Running pytest (quick subset)..."
docker run --rm --gpus all --shm-size=8g "$IMAGE_NAME:$IMAGE_TAG" \
    pytest tests/o3/tensor_product_test.py -v --tb=short -x -q

echo ""
echo "============================================="
echo "✓ All tests completed"
echo "============================================="
