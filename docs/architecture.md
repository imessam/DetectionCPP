# Architecture

`DetectionCPP` eliminates duplication between `YOLO-ONNX` and `RF-DETR-ONNX` by sharing ONNX Runtime session management, timing instrumentation, path resolution, class label loading, and visualization in a common base layer while keeping model-specific pre/post-processing cleanly isolated.

## System Overview

```mermaid
flowchart TD
    YAML["YAML / DET_BACKEND"] --> Config["DetectionConfig (libs/Config)"]
    Config --> Factory["DetectorFactory"]
    Factory --> IDetector["IDetector"]
    IDetector --> Base["BaseOnnxDetector (Template Method)"]
    Base --> ORT["Shared OnnxRuntimeSession (FP32 / FP16 / TRT)"]
    Base --> Yolo["DetectorYolo (detector_yolo.{hpp,cpp})"]
    Base --> Rfdetr["DetectorRfdetr (detector_rfdetr.{hpp,cpp})"]
    Yolo --> Out["detectiondata::Detection (libs/DetectionData)"]
    Rfdetr --> Out
```

## Layer Responsibilities

| Layer | Files | Responsibility |
| :--- | :--- | :--- |
| Configuration | `include/detection_cpp/detection_config.hpp`, `libs/Config/` | Loads YAML + `DET_BACKEND` env var, validates ranges/providers |
| Factory | `include/detection_cpp/detector_factory.hpp`, `src/detector_factory.cpp` | Thread-safe backend registry (`yolo`, `rfdetr`, custom backends) |
| Interface | `include/detection_cpp/idetector.hpp` | Pure virtual detector contract (`predict`, `warmup`, `backendName`, etc.) |
| Template Base | `include/detection_cpp/base_onnx_detector.hpp`, `src/base_onnx_detector.cpp` | Shared `OnnxRuntimeSession`, `resolveProjectPath()`, timing, thread-safe `PreprocessContext` |
| ONNX Session | `include/detection_cpp/onnx_runtime.hpp`, `src/onnx_runtime.cpp` | Process-wide `Ort::Env`, provider selection, TRT FP16 cache, IEEE-754 FP16 buffers |
| YOLO Backend | `include/detection_cpp/detector_yolo.hpp`, `src/detector_yolo.cpp` | Ultralytics letterbox, float un-letterbox, class-aware NMS, END2END (`[1, N, 6]`) |
| RF-DETR Backend | `include/detection_cpp/detector_rfdetr.hpp`, `src/detector_rfdetr.cpp` | ImageNet normalize, `cxcywh` decode, sigmoid logits, optional `Mask` output |
| Data Types | `libs/DetectionData/` | OpenCV-free `BoundingBox`, `NormalizedBoundingBox`, `Mask`, `Detection` + `detection_cv.hpp` |
| Logging | `include/detection_cpp/logger.hpp` | Adapter to `imessam/Logger` with thread-safe header-only fallback |

## Thread Safety

`BaseOnnxDetector::predict(...)` is marked `const` and stores all per-image geometry in a stack-local `PreprocessContext` struct, allowing concurrent inference calls against the same detector instance.
