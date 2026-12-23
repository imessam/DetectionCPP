#include "detection_cpp/detector_factory.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

namespace detection_cpp {

namespace {

class DummyDetector final : public IDetector {
public:
  explicit DummyDetector(const DetectionConfig &cfg) : cfg_(cfg) {}
  void warmup() override {}
  void predict(const cv::Mat &, std::vector<detectiondata::Detection> &dets,
               Timings &) const override {
    dets.clear();
  }
  void predict(const cv::Mat &, std::vector<detectiondata::Detection> &dets,
               Timings &, const InferenceParams &) const override {
    dets.clear();
  }
  [[nodiscard]] auto backendName() const -> std::string override {
    return "dummy_custom";
  }
  [[nodiscard]] auto activeProvider() const -> std::string override {
    return "DummyProvider";
  }
  [[nodiscard]] auto classNames() const
      -> const std::vector<std::string> & override {
    return names_;
  }
  [[nodiscard]] auto defaultParams() const -> InferenceParams override {
    return cfg_.inferenceParams();
  }

private:
  DetectionConfig cfg_;
  std::vector<std::string> names_{"widget"};
};

} // namespace

TEST(FactoryTest, BuiltInBackendsRegistered) {
  const auto backends = DetectorFactory::registeredBackends();
  EXPECT_NE(std::find(backends.begin(), backends.end(), "yolo"),
            backends.end());
  EXPECT_NE(std::find(backends.begin(), backends.end(), "rfdetr"),
            backends.end());
}

TEST(FactoryTest, CustomBackendRegistrationAndYamlCreation) {
  DetectorFactory::registerBackend(
      "dummy_custom", [](const DetectionConfig &cfg) {
        return std::make_unique<DummyDetector>(cfg);
      });

  const auto tmp = std::filesystem::temp_directory_path() / "dummy_cfg.yaml";
  {
    std::ofstream ofs(tmp);
    ofs << "backend: dummy_custom\n"
        << "model_path: fake.onnx\n"
        << "device: cpu\n";
  }

  auto detector = DetectorFactory::createFromYaml(tmp.string());
  ASSERT_NE(detector, nullptr);
  EXPECT_EQ(detector->backendName(), "dummy_custom");
  EXPECT_EQ(detector->activeProvider(), "DummyProvider");

  std::filesystem::remove(tmp);
}

TEST(FactoryTest, UnknownBackendAndMissingYamlThrow) {
  const auto missing =
      std::filesystem::temp_directory_path() / "does_not_exist_detcpp.yaml";
  EXPECT_THROW((void)DetectorFactory::createFromYaml(missing.string()),
               std::runtime_error);

  const auto bad = std::filesystem::temp_directory_path() / "unknown_det.yaml";
  {
    std::ofstream ofs(bad);
    ofs << "backend: nonexistent_backend\n"
        << "model_path: fake.onnx\n";
  }
  EXPECT_THROW((void)DetectorFactory::createFromYaml(bad.string()),
               std::invalid_argument);
  std::filesystem::remove(bad);
}

TEST(FactoryTest, EnvBackendCaseInsensitive) {
  struct EnvGuard {
    std::string key;
    bool had_prev{false};
    std::string prev_val;
    explicit EnvGuard(std::string k) : key(std::move(k)) {
      if (const char *old = std::getenv(key.c_str())) { // NOLINT
        had_prev = true;
        prev_val = old;
      }
    }
    void set(const char *val) const { setenv(key.c_str(), val, 1); } // NOLINT
    ~EnvGuard() {
      if (had_prev) {
        setenv(key.c_str(), prev_val.c_str(), 1); // NOLINT
      } else {
        unsetenv(key.c_str()); // NOLINT
      }
    }
  };

  EnvGuard guard("DET_BACKEND");

  // Create temp YAML configs for CI environments where real weights are absent.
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

  // Test YOLO and RfDetr using real models when staged, otherwise verify
  // case-insensitive selection error comes from ONNX load (not unknown backend).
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
    ASSERT_NE(yolo, nullptr);
    EXPECT_EQ(yolo->backendName(), "yolo");

    guard.set("RfDetr");
    auto rfdetr = DetectorFactory::createFromEnv();
    ASSERT_NE(rfdetr, nullptr);
    EXPECT_EQ(rfdetr->backendName(), "rfdetr");
  } else {
    guard.set("YOLO");
    EXPECT_THROW((void)DetectorFactory::createFromEnv(dir.string()),
                 std::runtime_error);
    guard.set("RfDetr");
    EXPECT_THROW((void)DetectorFactory::createFromEnv(dir.string()),
                 std::runtime_error);
  }

  std::filesystem::remove_all(dir);
}

} // namespace detection_cpp
