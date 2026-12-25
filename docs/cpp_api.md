# C++23 API Reference

All public classes and helpers live in the `detection_cpp` namespace, returning `std::expected<T, DetectionError>` with zero library exceptions, zero mutable output parameters, and zero anonymous namespaces.

---

## `ObjectDetectionBase`

**Header:** `include/detection_cpp/object_detection_base.hpp`

```cpp
class ObjectDetectionBase {
public:
  virtual ~ObjectDetectionBase() = default;

  [[nodiscard]] virtual auto warmup()
      -> std::expected<void, DetectionError> = 0;

  [[nodiscard]] auto predict(const cv::Mat &image) const
      -> std::expected<PredictionResult, DetectionError>;

  [[nodiscard]] virtual auto predict(const cv::Mat &image,
                                     const InferenceParams &params) const
      -> std::expected<PredictionResult, DetectionError> = 0;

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
  using CreatorFn = std::function<std::expected<
      std::unique_ptr<ObjectDetectionBase>, DetectionError>(
      const DetectionConfig &)>;

  [[nodiscard]] static auto registerBackend(std::string_view name,
                                            CreatorFn creator)
      -> std::expected<void, DetectionError>;
  [[nodiscard]] static auto registeredBackends() -> std::vector<std::string>;
  [[nodiscard]] static auto create(const DetectionConfig &config)
      -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError>;
  [[nodiscard]] static auto createFromYaml(std::string_view yaml_path)
      -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError>;
  [[nodiscard]] static auto createFromEnv(std::string_view config_dir = "")
      -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError>;
};
```

Built-in backends `"yolo"` (`ObjectDetectionYolo::create`) and `"rfdetr"` (`ObjectDetectionRfdetr::create`) are registered lazily on first access inside `RegistryState::ensureBuiltinsRegisteredLocked()`.

---

## `DetectionUtils`

**Header:** `include/detection_cpp/utils.hpp`

- `errorToString(DetectionError error) noexcept -> std::string_view`
- `loadClassNames(std::string_view path) -> std::expected<std::vector<std::string>, DetectionError>`
- `drawDetections(image, detections, class_names = {}, fps = -1.0) -> std::expected<cv::Mat, DetectionError>`
- `saveDetections(image, detections, save_path, class_names = {}) -> std::expected<void, DetectionError>`

---

## Supporting Types (`types.hpp`)

```cpp
enum class DetectionError : std::uint8_t {
  ConfigError,
  InvalidConfig,
  UnknownBackend,
  InvalidBackend,
  InvalidOutputFormat,
  ModelInitFailed,
  WarmupFailed,
  EmptyImage,
  InferenceFailed,
  FileNotFound,
  SaveFailed
};

struct PredictionResult {
  std::vector<detectiondata::Detection> detections;
  Timings timings;
};
```
