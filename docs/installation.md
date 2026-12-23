# Installation

## Prerequisites

- **C++20 compiler**: GCC 11+, Clang 14+, or MSVC 2022
- **CMake**: 3.15+
- **OpenCV**: 4.x (`libopencv-dev`)
- **yaml-cpp**: (`libyaml-cpp-dev`)
- **ONNX Runtime**: v1.17+ C++ SDK (CPU or GPU/TensorRT build)
- **GoogleTest** *(optional, for `ENABLE_TESTS=ON`)*: system `libgtest-dev` preferred, automatic `FetchContent` fallback

## Build & Test

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON \
  -DENABLE_EXAMPLES=ON \
  -DENABLE_BENCHMARKS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime

cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

## CMake Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_TESTS` | `OFF` | Build GTest suites (`test_config`, `test_utils`, `test_factory`, `test_detectors`) |
| `ENABLE_EXAMPLES` | `ON` | Build `detection_image_inference`, `detection_video_inference`, and `detection_demo` |
| `ENABLE_BENCHMARKS` | `ON` | Build `detection_benchmark` |
| `USE_EXTERNAL_LOGGER` | `ON` | Use installed `imessam/Logger` if found via `find_package(Logger QUIET)` |
| `FETCH_EXTERNAL_LOGGER` | `OFF` | Fetch `imessam/Logger` via `FetchContent` when not installed |
| `ENABLE_CLANG_TIDY` | `OFF` | Enable opt-in `clang-tidy` checks (never runs `--fix`) |
| `ONNXRUNTIME_ROOT_DIR` | auto | Path to ONNX Runtime SDK |

## Staging Models

No model binaries are tracked in git. Copy or export ONNX models into `models/onnx/` (gitignored):

- `models/onnx/yolo11n.onnx` (export from `YOLO-ONNX` via `tools/export_yolo.py`)
- `models/onnx/rf-detr-nano.onnx` (and optional `rf-detr-small.onnx`, etc. from `RF-DETR-ONNX`)
