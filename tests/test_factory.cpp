#include "detection_cpp/detector_factory.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <utility>

namespace detection_cpp {

class FactoryTestSupport {
public:
  class DummyDetector final : public ObjectDetectionBase {
  public:
    explicit DummyDetector(const DetectionConfig &cfg)
        : ObjectDetectionBase(
              "dummy_custom",
              cfg.inferenceParams().value_or(InferenceParams{}), {"widget"}) {}
    [[nodiscard]] auto warmup() -> std::expected<void, DetectionError> override {
      return {};
    }
    [[nodiscard]] auto predict(const cv::Mat &,
                               const InferenceParams &) const
        -> std::expected<PredictionResult, DetectionError> override {
      return PredictionResult{};
    }
    [[nodiscard]] auto activeProvider() const -> std::string override {
      return "DummyProvider";
    }
  };

  class EnvGuard {
  public:
    explicit EnvGuard(std::string key) : key_(std::move(key)) {
      if (const char *old = std::getenv(key_.c_str())) { // NOLINT
        had_prev_ = true;
        prev_val_ = old;
      }
    }
    void set(const char *val) const { setenv(key_.c_str(), val, 1); } // NOLINT
    ~EnvGuard() {
      if (had_prev_) {
        setenv(key_.c_str(), prev_val_.c_str(), 1); // NOLINT
      } else {
        unsetenv(key_.c_str()); // NOLINT
      }
    }

  private:
    std::string key_;
    bool had_prev_{false};
    std::string prev_val_;
  };
};

TEST(FactoryTest, BuiltInBackendsRegistered) {
  const auto backends = DetectorFactory::registeredBackends();
  EXPECT_NE(std::find(backends.begin(), backends.end(), "yolo"),
            backends.end());
  EXPECT_NE(std::find(backends.begin(), backends.end(), "rfdetr"),
            backends.end());
}

TEST(FactoryTest, CustomBackendRegistrationAndYamlCreation) {
  const auto reg = DetectorFactory::registerBackend(
      "dummy_custom",
      [](const DetectionConfig &cfg)
          -> std::expected<std::unique_ptr<ObjectDetectionBase>,
                           DetectionError> {
        return std::unique_ptr<ObjectDetectionBase>(
            std::make_unique<FactoryTestSupport::DummyDetector>(cfg));
      });
  ASSERT_TRUE(reg.has_value());

  const auto tmp = std::filesystem::temp_directory_path() / "dummy_cfg.yaml";
  {
    std::ofstream ofs(tmp);
    ofs << "backend: dummy_custom\n"
        << "model_path: fake.onnx\n"
        << "device: cpu\n";
  }

  auto detector = DetectorFactory::createFromYaml(tmp.string());
  ASSERT_TRUE(detector.has_value());
  ASSERT_NE(*detector, nullptr);
  EXPECT_EQ((*detector)->backendName(), "dummy_custom");
  EXPECT_EQ((*detector)->activeProvider(), "DummyProvider");

  std::filesystem::remove(tmp);
}

TEST(FactoryTest, UnknownBackendAndMissingYamlReturnError) {
  const auto missing =
      std::filesystem::temp_directory_path() / "does_not_exist_detcpp.yaml";
  const auto missing_res = DetectorFactory::createFromYaml(missing.string());
  EXPECT_FALSE(missing_res.has_value());
  EXPECT_EQ(missing_res.error(), DetectionError::FileNotFound);

  const auto bad = std::filesystem::temp_directory_path() / "unknown_det.yaml";
  {
    std::ofstream ofs(bad);
    ofs << "backend: nonexistent_backend\n"
        << "model_path: fake.onnx\n";
  }
  const auto bad_res = DetectorFactory::createFromYaml(bad.string());
  EXPECT_FALSE(bad_res.has_value());
  EXPECT_EQ(bad_res.error(), DetectionError::UnknownBackend);
  std::filesystem::remove(bad);
}

TEST(FactoryTest, EnvBackendCaseInsensitive) {
  FactoryTestSupport::EnvGuard guard("DET_BACKEND");

  const auto dir = std::filesystem::temp_directory_path() / "detcpp_ci_env";
  std::filesystem::create_directories(dir);
  {
    std::ofstream ofs(dir / "config_yolo.yaml");
    ofs << "backend: yolo\nmodel_path: dummy_yolo.onnx\n";
  }
  {
    std::ofstream ofs(dir / "config_rfdetr.yaml");
    ofs << "backend: rfdetr\nmodel_path: dummy_rfdetr.onnx\n";
  }

#ifdef SOURCE_ROOT_DETECTION
  const std::filesystem::path root(DETCPP_XSTR(SOURCE_ROOT_DETECTION));
#else
  const std::filesystem::path root(".");
#endif
  const bool have_real =
      std::filesystem::exists(root / "models" / "onnx" / "yolo11n.onnx") &&
      std::filesystem::exists(root / "models" / "onnx" / "rf-detr-nano.onnx");

  if (have_real) {
    guard.set("YOLO");
    auto yolo = DetectorFactory::createFromEnv();
    ASSERT_TRUE(yolo.has_value());
    EXPECT_EQ((*yolo)->backendName(), "yolo");

    guard.set("RfDetr");
    auto rfdetr = DetectorFactory::createFromEnv();
    ASSERT_TRUE(rfdetr.has_value());
    EXPECT_EQ((*rfdetr)->backendName(), "rfdetr");
  } else {
    guard.set("YOLO");
    const auto yolo_res = DetectorFactory::createFromEnv(dir.string());
    EXPECT_FALSE(yolo_res.has_value());
    EXPECT_EQ(yolo_res.error(), DetectionError::ModelInitFailed);
    guard.set("RfDetr");
    const auto rf_res = DetectorFactory::createFromEnv(dir.string());
    EXPECT_FALSE(rf_res.has_value());
    EXPECT_EQ(rf_res.error(), DetectionError::ModelInitFailed);
  }

  std::filesystem::remove_all(dir);
}

} // namespace detection_cpp
