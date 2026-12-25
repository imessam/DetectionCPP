# Installation

## Prerequisites

- **C++20 compiler**: GCC 11+, Clang 14+, or MSVC 2022
- **CMake**: 3.15+
- **OpenCV**: 4.x (`libopencv-dev`)
- **yaml-cpp**: (`libyaml-cpp-dev`)
- **ONNX Runtime**: v1.17+ C++ SDK (CPU or GPU/TensorRT build)
- **GoogleTest** *(optional, for `ENABLE_TESTS=ON`)*: system `libgtest-dev` preferred, automatic `FetchContent` fallback

## Clone & Build

Clone recursively so `libs/Config`, `libs/YOLO-ONNX`, and `libs/RF-DETR-ONNX` (along with their `OnnxRuntime`, `DetectionData`, and `Logger` submodules) are initialized:

```bash
git clone --recursive https://github.com/imessam/DetectionCPP.git
cd DetectionCPP

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime

cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

## CMake Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_TESTS` | `OFF` | Build GTest suites (`test_config`, `test_utils`, `test_factory`, `test_detectors`) |
| `ONNXRUNTIME_ROOT_DIR` | auto | Path to ONNX Runtime SDK (also reads `ORT_ROOT`) |

## Staging Models

No model binaries are tracked in git. Copy or export ONNX models into `models/onnx/` (gitignored):

- `models/onnx/yolo11n.onnx` (export from `libs/YOLO-ONNX/tools/export_yolo.py`)
- `models/onnx/rf-detr-nano.onnx` (and optional `rf-detr-small.onnx`, etc. from `libs/RF-DETR-ONNX/tools/export.py`)
