# Quick Start

## 1. Switch Backends via `DET_BACKEND`

```bash
# YOLO11n backend
DET_BACKEND=yolo ./build/examples/detection_image_inference \
  --image assets/drone_street.jpg \
  --device cpu \
  --output output/yolo.jpg

# RF-DETR Nano backend
DET_BACKEND=rfdetr ./build/examples/detection_image_inference \
  --image assets/drone_street.jpg \
  --device cpu \
  --output output/rfdetr.jpg
```

Relative `model_path` and `labels_path` entries are resolved relative to the current working directory first, then relative to the project root (`SOURCE_ROOT_DETECTION`), so commands work identically from both the repo root and `build/`.

## 2. Run the Combined Demo

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

## 3. Load from YAML in C++

```cpp
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"

auto detector = detection_cpp::DetectorFactory::createFromYaml("configs/config_yolo.yaml");
// Or honor DET_BACKEND=yolo|rfdetr:
// auto detector = detection_cpp::DetectorFactory::createFromEnv("configs");

cv::Mat image = cv::imread("assets/drone_street.jpg");
std::vector<detectiondata::Detection> detections;
detection_cpp::Timings timings;
detector->predict(image, detections, timings);

detection_cpp::saveDetections(image, detections, "output/result.jpg", detector->classNames());
```

## 4. Register a Custom Backend

```cpp
detection_cpp::DetectorFactory::registerBackend("my_detector", [](const detection_cpp::DetectionConfig &cfg) {
  return std::make_unique<MyDetector>(cfg);
});
```
