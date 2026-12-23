# DetectionCPP

Unified **C++20** object detection library merging **YOLO** (YOLOv8/11/12 NMS and YOLOv10/26 NMS-free) and **RF-DETR** (detection & instance segmentation) behind a shared `OnnxRuntimeSession`, Template Method `BaseOnnxDetector`, registration-based `DetectorFactory`, YAML configuration (`libs/Config`), and `DET_BACKEND=yolo|rfdetr` environment selection.

| YOLO11n (`DET_BACKEND=yolo`) | RF-DETR Nano (`DET_BACKEND=rfdetr`) |
| :---: | :---: |
| ![YOLO Demo](assets/demo_yolo.jpg) | ![RF-DETR Demo](assets/demo_rfdetr.jpg) |

## Key Features

- **Single runtime, multiple backends**: swap between `yolo` (`DetectorYolo`) and `rfdetr` (`DetectorRfdetr`) via YAML or `DET_BACKEND=yolo|rfdetr` with zero code changes.
- **Factory pattern with custom registration**: add proprietary detectors via `DetectorFactory::registerBackend(...)`.
- **Shared hardened `OnnxRuntimeSession`**: process-wide `Ort::Env`, `Provider` filter (`AUTO`, `TensorRT`, `CUDA`, `CPU`), TensorRT FP16 engine cache (`trt_cache_path`), dynamic-shape safe warmup, and IEEE-754 FP16 conversion.
- **Unified output types**: shared OpenCV-free `libs/DetectionData` (`Detection` + optional `Mask` + `detection_cv.hpp` bridge), identical to `RF-DETR-ONNX` and `YOLO-ONNX`.
- **Optional `imessam/Logger`**: links installed or fetched `Logger::logger` with automatic thread-safe header-only fallback.

## Quick Navigation

- [Architecture](architecture.md) — class hierarchy, sequence flow, and backend extensibility
- [Installation](installation.md) — dependencies and C++20 CMake build options
- [Quick Start](quickstart.md) — `DET_BACKEND`, YAML loading, and CLI usage
- [C++ API](cpp_api.md) — `IDetector`, `BaseOnnxDetector`, `DetectorFactory`, `DetectorYolo`, `DetectorRfdetr`
- [Configuration & YAML](configuration.md) — `DetectionConfig` keys and `DET_BACKEND` resolution
- [Demos](demos.md) — running `detection_demo` and `demos/run_demo.sh`
- [Benchmarks](benchmarks.md) — automated C++ benchmarking across backends and models
- [Changelog](changes.md) — release notes
