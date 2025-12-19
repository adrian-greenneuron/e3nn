#!/bin/bash
# =============================================================================
# Build e3nn Docker image for DGX Spark (Blackwell)
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

IMAGE_NAME="e3nn-blackwell"
IMAGE_TAG="latest"

echo "============================================="
echo "Building e3nn for DGX Spark (Blackwell)"
echo "============================================="
echo "Context: $REPO_DIR"
echo "Image: $IMAGE_NAME:$IMAGE_TAG"
echo ""

cd "$REPO_DIR"

# Build with extended timeout for Triton installation
docker build \
    -f docker/Dockerfile \
    -t "$IMAGE_NAME:$IMAGE_TAG" \
    --shm-size=8g \
    .

echo ""
echo "============================================="
echo "✓ Successfully built: $IMAGE_NAME:$IMAGE_TAG"
echo "============================================="
echo ""
echo "Run tests with: ./docker/test.sh"
