#!/bin/bash
set -e

DEVICE="cpu"
IMAGE_PATH=""
ONNX_ROOT=""

usage() {
    echo "Usage: ./demos/run_demo.sh [OPTIONS]"
    echo "  -d <cpu|gpu>   Device override (default: cpu)"
    echo "  -i <path>      Input image path (default: assets/drone_street.jpg)"
    echo "  -o <path>      ONNX Runtime root directory (optional)"
    echo "  -h             Show help"
    exit 0
}

while getopts "d:i:o:h" opt; do
    case "$opt" in
        d) DEVICE=$OPTARG ;;
        i) IMAGE_PATH=$OPTARG ;;
        o) ONNX_ROOT=$OPTARG ;;
        h) usage ;;
        *) usage ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "$IMAGE_PATH" ]; then
    IMAGE_PATH="$REPO_ROOT/assets/drone_street.jpg"
fi

CMAKE_ONNX_ARG=""
if [ -n "$ONNX_ROOT" ]; then
    if [[ ! "$ONNX_ROOT" = /* ]]; then
        ONNX_ROOT="$REPO_ROOT/$ONNX_ROOT"
    fi
    CMAKE_ONNX_ARG="-DONNXRUNTIME_ROOT_DIR=$ONNX_ROOT"
fi

if [ ! -x "$REPO_ROOT/build/examples/detection_demo" ]; then
    echo ">>> Building detection_demo..."
    cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" -DCMAKE_BUILD_TYPE=Release -DENABLE_EXAMPLES=ON $CMAKE_ONNX_ARG
    cmake --build "$REPO_ROOT/build" --target detection_demo -j$(nproc)
fi

mkdir -p "$REPO_ROOT/output"

echo ">>> Running DetectionCPP demo with DET_BACKEND=yolo..."
DET_BACKEND=yolo "$REPO_ROOT/build/examples/detection_demo" --image "$IMAGE_PATH" --device "$DEVICE" --output "$REPO_ROOT/output/demo_yolo.jpg"

echo ">>> Running DetectionCPP demo with DET_BACKEND=rfdetr..."
DET_BACKEND=rfdetr "$REPO_ROOT/build/examples/detection_demo" --image "$IMAGE_PATH" --device "$DEVICE" --output "$REPO_ROOT/output/demo_rfdetr.jpg"
