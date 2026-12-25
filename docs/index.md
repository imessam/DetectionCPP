# DetectionCPP

Unified **C++23** object detection library wrapping **YOLO-ONNX** (YOLOv8/11/12 NMS and YOLOv10/26 NMS-free) and **RF-DETR-ONNX** (detection & instance segmentation) as git submodules behind `ObjectDetectionBase`, registration-based `DetectorFactory`, `std::expected<T, DetectionError>` error handling, YAML configuration (`Config`), and `DET_BACKEND=yolo|rfdetr` environment selection.

| YOLO11n (`DET_BACKEND=yolo`) | RF-DETR Nano (`DET_BACKEND=rfdetr`) |
| :---: | :---: |
| ![YOLO Demo](assets/demo_yolo.jpg) | ![RF-DETR Demo](assets/demo_rfdetr.jpg) |

## Key Features

- **Zero duplicated inference code**: delegates directly to `libs/YOLO-ONNX` (`yolo::YOLOModel`) and `libs/RF-DETR-ONNX` (`rfdetr::RFDETRModel`) through thin `ObjectDetectionYolo` and `ObjectDetectionRfdetr` adapters.
- **Single runtime, multiple backends**: swap between `yolo` and `rfdetr` via YAML or `DET_BACKEND=yolo|rfdetr` with zero code changes; shared submodules (`OnnxRuntime`, `DetectionData`, `Config`, `Logger`) are built **once**.
- **Factory pattern with custom registration**: add proprietary detectors deriving from `ObjectDetectionBase` via `DetectorFactory::registerBackend(...)`.
- **Shared hardened `OnnxRuntimeSession`**: process-wide `Ort::Env`, `Provider` filter (`AUTO`, `TensorRT`, `CUDA`, `CPU`), TensorRT FP16 engine cache (`trt_cache_path`), dynamic-shape safe warmup, and IEEE-754 FP16 conversion.
- **Unified output types**: shared OpenCV-free `detection_data::detection_data` (`Detection` + optional `Mask` + `detection_cv.hpp` bridge).

## Quick Navigation

- [Architecture](architecture.md) — class hierarchy, submodule wiring, and backend extensibility
- [Installation](installation.md) — dependencies and C++23 CMake build options
- [Quick Start](quickstart.md) — `DET_BACKEND`, YAML loading, and CLI usage
- [C++ API](cpp_api.md) — `ObjectDetectionBase`, `ObjectDetectionYolo`, `ObjectDetectionRfdetr`, `DetectorFactory`
- [Configuration & YAML](configuration.md) — `DetectionConfig` keys and `DET_BACKEND` resolution
- [Demos](demos.md) — running `detection_demo` and `demos/run_demo.sh`
- [Benchmarks](benchmarks.md) — automated C++ benchmarking across backends and models
- [Changelog](changes.md) — release notes
