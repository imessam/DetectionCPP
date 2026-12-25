#!/bin/bash
set -e

ITERATIONS=10
COOLDOWN_SECONDS=2
SLEEP_PER_IMAGE=0.1
VERBOSE=0
DEVICE_MODE="all"
RESULTS_DIR_OVERRIDE=""
ONNX_ROOT=""

usage() {
    echo "Usage: ./benchmarks/run_benchmarks.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -n <int>    Number of iterations (default: 10)"
    echo "  -c <float>  Cooldown seconds between benchmarks (default: 2)"
    echo "  -s <float>  Sleep per image iteration (default: 0.1)"
    echo "  -d <mode>   Devices to benchmark: cpu, gpu, or all (default: all)"
    echo "  -r <dir>    Custom results output directory (default: benchmarks/results)"
    echo "  -o <path>   ONNX Runtime root directory (optional)"
    echo "  -v          Enable verbose per-iteration logging"
    echo "  -h          Show this help message"
    echo ""
    echo "Example:"
    echo "  ./benchmarks/run_benchmarks.sh -d cpu -n 5 -c 0 -s 0 -v"
    exit 0
}

while getopts "n:c:s:d:r:o:vh" opt; do
    case "$opt" in
        n) ITERATIONS=$OPTARG ;;
        c) COOLDOWN_SECONDS=$OPTARG ;;
        s) SLEEP_PER_IMAGE=$OPTARG ;;
        d) DEVICE_MODE=$OPTARG ;;
        r) RESULTS_DIR_OVERRIDE=$OPTARG ;;
        o) ONNX_ROOT=$OPTARG ;;
        v) VERBOSE=1 ;;
        h) usage ;;
        *) usage ;;
    esac
done

case "$DEVICE_MODE" in
    cpu|gpu|all) ;;
    *) echo "Error: -d must be 'cpu', 'gpu', or 'all' (got '$DEVICE_MODE')"; exit 1 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="$REPO_ROOT/benchmarks"
MODELS_DIR="$REPO_ROOT/models/onnx"
IMAGES_DIR="$BENCH_DIR/assets/images"

if [ -n "$RESULTS_DIR_OVERRIDE" ]; then
    RESULTS_DIR="$RESULTS_DIR_OVERRIDE"
else
    RESULTS_DIR="$BENCH_DIR/results"
fi

CMAKE_ONNX_ARG=""
if [ -n "$ONNX_ROOT" ]; then
    if [[ ! "$ONNX_ROOT" = /* ]]; then
        ONNX_ROOT="$REPO_ROOT/$ONNX_ROOT"
    fi
    CMAKE_ONNX_ARG="-DONNXRUNTIME_ROOT_DIR=$ONNX_ROOT"
fi

VERBOSE_ARG=""
if [ "$VERBOSE" -eq 1 ]; then
    VERBOSE_ARG="--verbose"
fi

echo ">>> Cleaning old results in $RESULTS_DIR..."
rm -rf "$RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

echo "1 >>> Discovering ONNX models in $MODELS_DIR..."
mapfile -t MODELS < <(find "$MODELS_DIR" -type f -name '*.onnx' 2>/dev/null | sort)
if [ "${#MODELS[@]}" -eq 0 ]; then
    echo "Error: No ONNX models found in $MODELS_DIR."
    exit 1
fi
echo "Found ${#MODELS[@]} model(s):"
for m in "${MODELS[@]}"; do
    echo "  - $(basename "$m")"
done

echo "2 >>> Building C++ Benchmark (Release)..."
cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_BENCHMARKS=ON $CMAKE_ONNX_ARG
cmake --build "$REPO_ROOT/build" --target detection_benchmark -j$(nproc)

DEVICES=()
if [ "$DEVICE_MODE" = "all" ] || [ "$DEVICE_MODE" = "cpu" ]; then
    DEVICES+=("cpu")
fi
if [ "$DEVICE_MODE" = "all" ] || [ "$DEVICE_MODE" = "gpu" ]; then
    DEVICES+=("gpu")
fi

infer_backend() {
    local base
    base=$(basename "$1" | tr '[:upper:]' '[:lower:]')
    if [[ "$base" == *rfdetr* || "$base" == *rf-detr* || "$base" == *detr* ]]; then
        echo "rfdetr"
    else
        echo "yolo"
    fi
}

for model_path in "${MODELS[@]}"; do
    model_name=$(basename "$model_path" .onnx)
    backend=$(infer_backend "$model_path")
    echo ""
    echo "========================================="
    echo "Benchmarking [$backend]: $model_name"
    echo "========================================="

    for dev in "${DEVICES[@]}"; do
        if [ "$COOLDOWN_SECONDS" != "0" ]; then
            echo ">>> Resting for $COOLDOWN_SECONDS seconds..."
            sleep "$COOLDOWN_SECONDS"
        fi
        echo "3 >>> Running C++ [$backend] Benchmark (${dev^^})..."
        "$REPO_ROOT/build/benchmarks/detection_benchmark" \
            --backend "$backend" \
            --model "$model_path" \
            --input "$IMAGES_DIR" \
            --device "$dev" \
            --iterations "$ITERATIONS" \
            --sleep "$SLEEP_PER_IMAGE" \
            $VERBOSE_ARG \
            --output "$RESULTS_DIR/${backend}_${dev}_images_${model_name}.json"
    done
done

echo "4 >>> Generating Results Report..."
python3 "$BENCH_DIR/generate_report.py" --results-dir "$RESULTS_DIR" --output "$RESULTS_DIR/results.md"

echo ""
echo ">>> All Benchmarks Complete!"
echo "Results saved to: $RESULTS_DIR/"
echo "Report saved to: $RESULTS_DIR/results.md"
