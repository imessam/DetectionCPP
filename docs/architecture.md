# Architecture

`DetectionCPP` eliminates duplication by consuming [`YOLO-ONNX`](https://github.com/imessam/YOLO-ONNX), [`RF-DETR-ONNX`](https://github.com/imessam/RF-DETR-ONNX), and [`Config`](https://github.com/imessam/Config) (plus transitive [`OnnxRuntime`](https://github.com/imessam/OnnxRuntime), [`DetectionData`](https://github.com/imessam/DetectionData), and [`Logger`](https://github.com/imessam/Logger)) as git submodules rather than re-implementing detector logic.

## System Overview

```mermaid
flowchart TD
    YAML["YAML / DET_BACKEND"] --> Config["DetectionConfig (libs/Config)"]
    Config --> Factory["DetectorFactory"]
    Factory --> Base["ObjectDetectionBase"]
    Base --> Yolo["ObjectDetectionYolo"]
    Base --> Rfdetr["ObjectDetectionRfdetr"]
    Yolo --> YoloSub["yolo::YOLOModel (libs/YOLO-ONNX)"]
    Rfdetr --> RfSub["rfdetr::RFDETRModel (libs/RF-DETR-ONNX)"]
    YoloSub --> Shared["Shared Submodules (built ONCE)<br/>OnnxRuntime | DetectionData | Logger"]
    RfSub --> Shared
```

## Layer Responsibilities

| Layer | Files / Submodule | Responsibility |
| :--- | :--- | :--- |
| Configuration | `include/detection_cpp/detection_config.hpp`, `config_utils::config_utils` | Loads YAML + `DET_BACKEND` env var, validates ranges/providers |
| Factory | `include/detection_cpp/detector_factory.hpp`, `src/detector_factory.cpp` | Thread-safe backend registry (`yolo`, `rfdetr`, custom backends) |
| Base Class | `include/detection_cpp/object_detection_base.hpp`, `src/object_detection_base.cpp` | Shared backend name, default filtering params, class names, `resolveProjectPath()`, 3-arg `predict()` |
| YOLO Adapter | `include/detection_cpp/object_detection_yolo.hpp`, `src/object_detection_yolo.cpp` | Thin wrapper delegating to `yolo::YOLOModel` (`libs/YOLO-ONNX`, linked `PRIVATE`) |
| RF-DETR Adapter | `include/detection_cpp/object_detection_rfdetr.hpp`, `src/object_detection_rfdetr.cpp` | Thin wrapper delegating to `rfdetr::RFDETRModel` (`libs/RF-DETR-ONNX`, linked `PRIVATE`) |
| Submodule Targets | `libs/YOLO-ONNX`, `libs/RF-DETR-ONNX` | Full preprocessing, ONNX execution, NMS/END2END/mask postprocessing |
| Shared Targets | `libs/Config`, transitive `OnnxRuntime`, `DetectionData`, `Logger` | Single shared `detection_data::detection_data`, `config_utils::config_utils`, `Logger::logger`, `onnx_runtime::onnx_runtime` build |
| Visualization | `include/detection_cpp/utils.hpp`, `src/utils.cpp` | Class label loading, mask/box overlay drawing, and image saving |

## Header Isolation & Thread Safety

- `yolo_onnx` and `rfdetr_onnx` are linked `PRIVATE` on `detection_cpp` and forward-declared inside `object_detection_yolo.hpp` / `object_detection_rfdetr.hpp` so submodule headers (`utils.hpp`, `onnx_runtime.hpp`) never collide in downstream consumers.
- `ObjectDetectionBase::predict(...)`, `YOLOModel::predict(...)`, and `RFDETRModel::predict(...)` are all `const`, allowing concurrent inference calls against the same detector instance.
