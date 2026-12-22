#include "detection_cpp/detector_factory.hpp"
#include <algorithm>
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

} // namespace detection_cpp
