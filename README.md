# DetectionCPP

[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.17%2B-005CED.svg)](https://onnxruntime.ai/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

Unified **C++23** object detection library wrapping [`YOLO-ONNX`](https://github.com/imessam/YOLO-ONNX) and [`RF-DETR-ONNX`](https://github.com/imessam/RF-DETR-ONNX) as git submodules behind a common `ObjectDetectionBase` hierarchy (`ObjectDetectionYolo`, `ObjectDetectionRfdetr`), registration-based `DetectorFactory`, `std::expected<T, DetectionError>` error handling, YAML configuration ([`Config`](https://github.com/imessam/Config)), and `DET_BACKEND=yolo|rfdetr` environment selection—with **zero re-implemented inference code**.

| YOLO11n (`DET_BACKEND=yolo`) | RF-DETR Nano (`DET_BACKEND=rfdetr`) |
| :---: | :---: |
| ![YOLO Demo](assets/demo_yolo.jpg) | ![RF-DETR Demo](assets/demo_rfdetr.jpg) |

---

## Architecture

```mermaid
flowchart TD
    YAML["YAML / DET_BACKEND"] --> Config["DetectionConfig (libs/Config)"]
    Config --> Factory["DetectorFactory"]
    Factory --> Base["ObjectDetectionBase"]
    Base --> Yolo["ObjectDetectionYolo"]
    Base --> Rfdetr["ObjectDetectionRfdetr"]
    Yolo --> YoloSub["yolo::YOLOModel (libs/YOLO-ONNX submodule)"]
    Rfdetr --> RfSub["rfdetr::RFDETRModel (libs/RF-DETR-ONNX submodule)"]
    YoloSub --> Shared["Shared Submodules (built ONCE)<br/>OnnxRuntime | DetectionData | Logger"]
    RfSub --> Shared
```

---

## Quick Start

```bash
# Build with tests, examples, and benchmarks
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON -DENABLE_EXAMPLES=ON -DENABLE_BENCHMARKS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# Run both backends via DET_BACKEND=yolo|rfdetr
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

Switch backends directly from the environment variable:

```bash
DET_BACKEND=yolo ./build/examples/detection_image_inference --image assets/drone_street.jpg --device cpu --output output/yolo.jpg
DET_BACKEND=rfdetr ./build/examples/detection_image_inference --image assets/drone_street.jpg --device cpu --output output/rfdetr.jpg
```

---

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
max_number_boxes: 50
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
max_number_boxes: 50
trt_cache_path: models/trt_engines
```

---

## Library Usage & Custom Backends

```cpp
#include "detection_cpp/detector_factory.hpp"
#include "detection_cpp/utils.hpp"

auto detector = detection_cpp::DetectorFactory::createFromYaml("configs/config_yolo.yaml");
if (!detector) {
  return 1;
}
// Or load via DET_BACKEND environment variable:
// auto detector = detection_cpp::DetectorFactory::createFromEnv("configs");

cv::Mat image = cv::imread("assets/drone_street.jpg");
auto result = (*detector)->predict(image);
if (!result) {
  return 1;
}

(void)detection_cpp::DetectionUtils::saveDetections(
    image, result->detections, "output/result.jpg", (*detector)->classNames());
```

Registering a custom backend:
```cpp
(void)detection_cpp::DetectorFactory::registerBackend(
    "my_model",
    [](const auto &cfg)
        -> std::expected<std::unique_ptr<detection_cpp::ObjectDetectionBase>,
                         detection_cpp::DetectionError> {
      return MyDetector::create(cfg);
    });
```

---

## CMake Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_TESTS` | `OFF` | Build GTest suite (`test_config`, `test_utils`, `test_factory`, `test_detectors`) |
| `ENABLE_EXAMPLES` | `ON` | Build `detection_image_inference`, `detection_video_inference`, and `detection_demo` |
| `ENABLE_BENCHMARKS` | `ON` | Build `detection_benchmark` |
| `USE_EXTERNAL_LOGGER` | `ON` | Use installed `imessam/Logger` if present, else header-only fallback |
| `FETCH_EXTERNAL_LOGGER` | `OFF` | Fetch `imessam/Logger` via `FetchContent` when not installed |
| `ENABLE_CLANG_TIDY` | `OFF` | Opt-in `clang-tidy` checks (never runs `--fix`) |
| `ONNXRUNTIME_ROOT_DIR` | auto | Path to ONNX Runtime SDK |

---

## Demos & Benchmarks

### Demos

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
# Or single binary running both backends:
./build/examples/detection_demo --both --device cpu --image assets/drone_street.jpg
```

### Benchmarks

```bash
bash benchmarks/run_benchmarks.sh -d cpu -n 5 -c 0 -s 0 -o /path/to/onnxruntime
```

### Verified CPU Results

Measured on **Intel(R) Xeon(R) CPU @ 2.00GHz** (4 cores / 4 threads, 15.6 GB RAM, ONNX Runtime SDK v1.21.0, 5 iterations over 4 images; see [`benchmarks/results/results.md`](benchmarks/results/results.md)):

| Backend | Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rfdetr` | `rf-detr-nano` | CPU | `CPUExecutionProvider` | **1.34** | 163.57 | 0.09 | 166.03 | 6.02 |
| `rfdetr` | `rf-detr-small` | CPU | `CPUExecutionProvider` | 1.80 | 290.64 | **0.09** | 292.43 | 3.42 |
| `yolo` | `yolo11n` | CPU | `CPUExecutionProvider` | 1.69 | **65.49** | 2.41 | **69.51** | **14.39** |

---

## Documentation

Build the MkDocs Material site locally:

```bash
pip install "mkdocs==1.6.1" "mkdocs-material>=9.5.0"
mkdocs serve        # live preview
mkdocs build --strict
```

See [`changes.md`](changes.md) for detailed release notes and [`PLAN.md`](PLAN.md) for the multi-repo unification plan.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
