# C++ API Reference

All public classes and helpers live in the `detection_cpp` namespace, returning shared `detectiondata::Detection` objects from `libs/DetectionData`.

---

## `IDetector`

**Header:** `include/detection_cpp/idetector.hpp`

```cpp
class IDetector {
public:
  virtual ~IDetector() = default;
  virtual void warmup() = 0;

  virtual void predict(const cv::Mat &image,
                       std::vector<detectiondata::Detection> &detections,
                       Timings &timings) const = 0;

  virtual void predict(const cv::Mat &image,
                       std::vector<detectiondata::Detection> &detections,
                       Timings &timings,
                       const InferenceParams &params) const = 0;

  [[nodiscard]] virtual auto backendName() const -> std::string = 0;
  [[nodiscard]] virtual auto activeProvider() const -> std::string = 0;
  [[nodiscard]] virtual auto classNames() const -> const std::vector<std::string> & = 0;
  [[nodiscard]] virtual auto defaultParams() const -> InferenceParams = 0;
};
```

---

## `DetectorFactory`

**Header:** `include/detection_cpp/detector_factory.hpp`

```cpp
class DetectorFactory {
public:
  using CreatorFn =
      std::function<std::unique_ptr<IDetector>(const DetectionConfig &)>;

  static void registerBackend(const std::string &name, CreatorFn creator);
  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;
  [[nodiscard]] static auto create(const DetectionConfig &config) -> std::unique_ptr<IDetector>;
  [[nodiscard]] static auto createFromYaml(const std::string &yaml_path) -> std::unique_ptr<IDetector>;
  [[nodiscard]] static auto createFromEnv(const std::string &config_dir = "") -> std::unique_ptr<IDetector>;
};
```

Built-in backends `"yolo"` (`DetectorYolo`) and `"rfdetr"` (`DetectorRfdetr`) are registered lazily on first access to avoid static initialization order hazards.

---

## `BaseOnnxDetector`

**Header:** `include/detection_cpp/base_onnx_detector.hpp`

Template Method base class implementing `IDetector`. Subclasses only override:

- `preprocess(const cv::Mat &image, cv::Mat &input_tensor, PreprocessContext &ctx) const`
- `postprocess(const std::vector<cv::Mat> &outputs, const PreprocessContext &ctx, const InferenceParams &params, std::vector<detectiondata::Detection> &detections) const`

---

## Concrete Backends

### `DetectorYolo`

**Header:** `include/detection_cpp/detector_yolo.hpp`

- Supports `YoloOutputFormat::{AUTO, NMS, END2END}`.
- Standard NMS: `[1, 4+C, N]` and `[1, N, 4+C]` (YOLOv8 / YOLO11 / YOLO12).
- End-to-end NMS-free: `[1, N, 6]` (YOLOv10 / YOLO26).
- Reads optional YAML extra key `output_format` (`auto`, `nms`, `end2end`).

### `DetectorRfdetr`

**Header:** `include/detection_cpp/detector_rfdetr.hpp`

- ImageNet normalization (`mean={0.485, 0.456, 0.406}`, `std={0.229, 0.224, 0.225}`).
- Named output lookup (`dets`/`boxes`, `labels`/`logits`, `masks`) with positional fallback.
- Populates `detectiondata::Detection::mask` for segmentation models.

---

## Supporting Types (`types.hpp`)

```cpp
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

struct Timings {
  float preprocess{0.0F};
  float ort_run{0.0F};
  float postprocess{0.0F};
  float total{0.0F};
};

struct InferenceParams {
  float conf_threshold{0.25F};
  float iou_threshold{0.45F};
  int max_number_boxes{300};
};
```
