# DetectionCPP

Unified **C++20** object detection library merging **YOLO** (YOLOv8/11/12 NMS and YOLOv10/26 NMS-free) and **RF-DETR** (detection & instance segmentation) behind a shared `OnnxRuntimeSession`, Template Method `BaseOnnxDetector`, registration-based `DetectorFactory`, and YAML/`DET_BACKEND` configuration via `libs/Config`.

## Architecture

```mermaid
flowchart TD
    YAML["YAML / DET_BACKEND"] --> Config["DetectionConfig (libs/Config)"]
    Config --> Factory["DetectorFactory"]
    Factory --> IDetector["IDetector"]
    IDetector --> Base["BaseOnnxDetector (Template Method)"]
    Base --> ORT["Shared OnnxRuntimeSession (FP32 / FP16 / TRT)"]
    Base --> Yolo["YoloDetector (letterbox + NMS / END2END)"]
    Base --> Rfdetr["RfdetrDetector (ImageNet + sigmoid + Mask)"]
    Yolo --> Out["detectiondata::Detection (libs/DetectionData)"]
    Rfdetr --> Out
```

## YAML Configuration

`configs/config_yolo.yaml`:
```yaml
backend: yolo
model_path: models/onnx/yolo11n.onnx
labels_path: configs/coco.names
device: gpu
provider: auto
conf_threshold: 0.25
iou_threshold: 0.45
max_number_boxes: 300
trt_cache_path: models/trt_engines
output_format: auto
```

`configs/config_rfdetr.yaml`:
```yaml
backend: rfdetr
model_path: models/onnx/rf-detr-nano.onnx
labels_path: ""
device: gpu
provider: auto
conf_threshold: 0.5
iou_threshold: 0.45
max_number_boxes: 300
trt_cache_path: models/trt_engines
```

## Usage

```cpp
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"

auto detector = detection_cpp::DetectorFactory::createFromYaml("configs/config_yolo.yaml");
// Or load via DET_BACKEND environment variable:
// auto detector = detection_cpp::DetectorFactory::createFromEnv("configs");

cv::Mat image = cv::imread("assets/drone_street.jpg");
std::vector<detectiondata::Detection> detections;
detection_cpp::Timings timings;
detector->predict(image, detections, timings);

detection_cpp::saveDetections(image, detections, "output/result.jpg", detector->classNames());
```

Registering a custom backend:
```cpp
detection_cpp::DetectorFactory::registerBackend("my_model", [](const auto &cfg) {
  return std::make_unique<MyDetector>(cfg);
});
```

## Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON -DENABLE_EXAMPLES=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

Optional flags:
- `-DUSE_EXTERNAL_LOGGER=ON` (default): uses installed `imessam/Logger` if present, else built-in thread-safe fallback.
- `-DFETCH_EXTERNAL_LOGGER=ON`: fetches `imessam/Logger` via `FetchContent` if not installed.
- `-DENABLE_CLANG_TIDY=ON`: opt-in `clang-tidy` checks (never runs `--fix`).

## CLI Examples

```bash
./build/examples/detection_image_inference \
  --config configs/config_yolo.yaml \
  --image assets/drone_street.jpg \
  --output output/yolo.jpg
```
