#include "config_loader.h"
#include "detection_cpp/detection_config.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

namespace detection_cpp {

TEST(DetectionConfigTest, ValidatesRequiredAndRanges) {
  DetectionConfig cfg;
  EXPECT_THROW(cfg.validate(), std::invalid_argument); // empty model_path

  cfg.params[DetectionConfig::KEY_MODEL_PATH] = "model.onnx";
  EXPECT_NO_THROW(cfg.validate());

  cfg.params[DetectionConfig::KEY_DEVICE] = "tpu";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);
  cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";

  cfg.params[DetectionConfig::KEY_PROVIDER] = "rocm";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);
  cfg.params[DetectionConfig::KEY_PROVIDER] = "auto";

  cfg.params[DetectionConfig::KEY_CONF_THRESHOLD] = "1.5";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);
  cfg.params[DetectionConfig::KEY_CONF_THRESHOLD] = "0.3";

  cfg.params[DetectionConfig::KEY_IOU_THRESHOLD] = "-0.1";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);
  cfg.params[DetectionConfig::KEY_IOU_THRESHOLD] = "0.4";

  cfg.params[DetectionConfig::KEY_MAX_BOXES] = "0";
  EXPECT_THROW(cfg.validate(), std::invalid_argument);
  cfg.params[DetectionConfig::KEY_MAX_BOXES] = "100";
  EXPECT_NO_THROW(cfg.validate());
}

TEST(DetectionConfigTest, LoadsYamlAndExtraParams) {
  const auto tmp =
      std::filesystem::temp_directory_path() / "detcpp_custom_cfg.yaml";
  {
    std::ofstream ofs(tmp);
    ofs << "backend: yolo\n"
        << "model_path: dummy.onnx\n"
        << "device: cpu\n"
        << "provider: cpu\n"
        << "conf_threshold: 0.42\n"
        << "iou_threshold: 0.55\n"
        << "max_number_boxes: 120\n"
        << "output_format: end2end\n";
  }

  DetectionConfig cfg;
  ConfigLoader::loadFromYamlFile(cfg, tmp.string());
  EXPECT_NO_THROW(cfg.validate());
  EXPECT_EQ(cfg.getBackendName(), "yolo");
  EXPECT_EQ(cfg.modelPath(), "dummy.onnx");
  EXPECT_EQ(cfg.device(), "cpu");
  EXPECT_EQ(cfg.provider(), Provider::CPU);
  EXPECT_FLOAT_EQ(cfg.confThreshold(), 0.42F);
  EXPECT_FLOAT_EQ(cfg.iouThreshold(), 0.55F);
  EXPECT_EQ(cfg.maxNumberBoxes(), 120);
  EXPECT_EQ(cfg.extraParam("output_format"), "end2end");

  std::filesystem::remove(tmp);
}

TEST(DetectionConfigTest, EnvVarOverrideSelectsBackend) {
  const auto dir = std::filesystem::temp_directory_path() / "detcpp_env_cfgs";
  std::filesystem::create_directories(dir);
  {
    std::ofstream ofs(dir / "config_rfdetr.yaml");
    ofs << "backend: rfdetr\n"
        << "model_path: rfdetr.onnx\n"
        << "conf_threshold: 0.6\n";
  }

  setenv("DET_BACKEND", "rfdetr", 1); // NOLINT
  DetectionConfig cfg;
  cfg.config_dir = dir.string();
  ConfigLoader::load(cfg);
  unsetenv("DET_BACKEND"); // NOLINT

  EXPECT_EQ(cfg.getBackendName(), "rfdetr");
  EXPECT_EQ(cfg.modelPath(), "rfdetr.onnx");
  EXPECT_FLOAT_EQ(cfg.confThreshold(), 0.6F);

  std::filesystem::remove_all(dir);
}

TEST(DetectionConfigTest, YamlMaxDetectionsDefaultAndAlias) {
  DetectionConfig defaults;
  EXPECT_EQ(defaults.maxNumberBoxes(), 50);
  EXPECT_EQ(defaults.maxDetections(), 50);
  EXPECT_EQ(InferenceParams{}.max_number_boxes, 50);

  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "detcpp_max_dets_cfgs";
  std::filesystem::create_directories(tmp_dir);

  // 1. Omitting both keys defaults to 50
  const auto omitted = tmp_dir / "config_yolo.yaml";
  {
    std::ofstream ofs(omitted);
    ofs << "backend: yolo\nmodel_path: dummy.onnx\n";
  }
  DetectionConfig cfg_default;
  ConfigLoader::loadFromYamlFile(cfg_default, omitted.string());
  EXPECT_NO_THROW(cfg_default.validate());
  EXPECT_EQ(cfg_default.maxNumberBoxes(), 50);
  EXPECT_EQ(cfg_default.inferenceParams().max_number_boxes, 50);

  // 2. Using max_detections alias sets the limit
  const auto alias_yaml = tmp_dir / "config_alias.yaml";
  {
    std::ofstream ofs(alias_yaml);
    ofs << "backend: rfdetr\nmodel_path: dummy.onnx\nmax_detections: 15\n";
  }
  DetectionConfig cfg_alias;
  ConfigLoader::loadFromYamlFile(cfg_alias, alias_yaml.string());
  EXPECT_NO_THROW(cfg_alias.validate());
  EXPECT_EQ(cfg_alias.maxNumberBoxes(), 15);
  EXPECT_EQ(cfg_alias.maxDetections(), 15);
  EXPECT_EQ(cfg_alias.inferenceParams().max_number_boxes, 15);

  // 3. Invalid max_detections <= 0 fails validation
  const auto bad_yaml = tmp_dir / "config_bad.yaml";
  {
    std::ofstream ofs(bad_yaml);
    ofs << "backend: rfdetr\nmodel_path: dummy.onnx\nmax_detections: 0\n";
  }
  DetectionConfig cfg_bad;
  ConfigLoader::loadFromYamlFile(cfg_bad, bad_yaml.string());
  EXPECT_THROW(cfg_bad.validate(), std::invalid_argument);

  std::filesystem::remove_all(tmp_dir);
}

} // namespace detection_cpp
