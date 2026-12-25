# C++ API Reference

All public classes and helpers live in the `detection_cpp` namespace, returning shared `detectiondata::Detection` objects from `ComputerVision-core`.

---

## `ObjectDetectionBase`

**Header:** `include/detection_cpp/object_detection_base.hpp`

```cpp
class ObjectDetectionBase {
public:
  explicit ObjectDetectionBase(const DetectionConfig &config,
                               std::string backend_name);
  explicit ObjectDetectionBase(std::string backend_name,
                               InferenceParams default_params = {},
                               std::vector<std::string> class_names = {});
  virtual ~ObjectDetectionBase() = default;

  virtual void warmup() = 0;

  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings) const;

  virtual void predict(const cv::Mat &image,
                       std::vector<detectiondata::Detection> &detections,
                       Timings &timings,
                       const InferenceParams &params) const = 0;

  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;
  [[nodiscard]] auto backendName() const -> std::string;
  [[nodiscard]] auto classNames() const -> const std::vector<std::string> &;
  [[nodiscard]] auto defaultParams() const -> InferenceParams;
};
```

---

## `DetectorFactory`

**Header:** `include/detection_cpp/detector_factory.hpp`

```cpp
class DetectorFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<ObjectDetectionBase>(
      const DetectionConfig &)>;

  static void registerBackend(const std::string &name, CreatorFn creator);
  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;
  [[nodiscard]] static auto create(const DetectionConfig &config)
      -> std::unique_ptr<ObjectDetectionBase>;
  [[nodiscard]] static auto createFromYaml(const std::string &yaml_path)
      -> std::unique_ptr<ObjectDetectionBase>;
  [[nodiscard]] static auto createFromEnv(const std::string &config_dir = "")
      -> std::unique_ptr<ObjectDetectionBase>;
};
```

Built-in backends `"yolo"` (`ObjectDetectionYolo`) and `"rfdetr"` (`ObjectDetectionRfdetr`) are registered lazily on first access to avoid static initialization order hazards.

---

## Concrete Adapters

### `ObjectDetectionYolo`

**Header:** `include/detection_cpp/object_detection_yolo.hpp`

Thin `final` subclass of `ObjectDetectionBase` owning a `std::unique_ptr<yolo::YOLOModel>` from `libs/YOLO-ONNX`. Supports standard NMS (`[1, 4+C, N]`, `[1, N, 4+C]`) and end-to-end NMS-free (`[1, N, 6]`) via YAML extra key `output_format` (`auto`, `nms`, `end2end`).

### `ObjectDetectionRfdetr`

**Header:** `include/detection_cpp/object_detection_rfdetr.hpp`

Thin `final` subclass of `ObjectDetectionBase` owning a `std::unique_ptr<rfdetr::RFDETRModel>` from `libs/RF-DETR-ONNX`. Supports 200/300-query detection heads and optional instance segmentation `Mask` outputs.

---

## Supporting Types (`types.hpp`)

```cpp
using cv_core::Provider;

struct Timings {
  float preprocess{0.0F};
  float ort_run{0.0F};
  float postprocess{0.0F};
  float total{0.0F};
};

struct InferenceParams {
  float conf_threshold{0.25F};
  float iou_threshold{0.45F};
  int max_number_boxes{50};
};
```
