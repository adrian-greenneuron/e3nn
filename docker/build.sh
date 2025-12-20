#!/bin/bash
# =============================================================================
# Build e3nn Docker image for DGX Spark (Blackwell)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

# Configurable via environment variables
IMAGE_NAME="${IMAGE_NAME:-e3nn-blackwell}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}"

echo "============================================="
echo "Building e3nn for DGX Spark (Blackwell)"
echo "============================================="
echo "Context: $REPO_DIR"
echo "Image:   $IMAGE_NAME:$IMAGE_TAG"
echo "Base:    $BASE_IMAGE"
echo ""

cd "$REPO_DIR"
START_TIME=$(date +%s)

# Build with BuildKit for better caching and parallel builds
DOCKER_BUILDKIT=1 docker build \
    -f docker/Dockerfile \
    -t "$IMAGE_NAME:$IMAGE_TAG" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    .

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "============================================="
echo "✓ Successfully built: $IMAGE_NAME:$IMAGE_TAG"
echo "  Build time: ${DURATION}s"
echo "============================================="
echo ""
echo "Run tests with: ./docker/test.sh"
