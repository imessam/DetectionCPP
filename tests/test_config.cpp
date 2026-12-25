#include "config_loader.h"
#include "detection_cpp/detection_config.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

namespace detection_cpp {

TEST(DetectionConfigTest, ValidatesRequiredAndRanges) {
  DetectionConfig cfg;
  EXPECT_FALSE(cfg.validate().has_value());

  cfg.params[DetectionConfig::KEY_MODEL_PATH] = "model.onnx";
  EXPECT_TRUE(cfg.validate().has_value());

  cfg.params[DetectionConfig::KEY_DEVICE] = "tpu";
  EXPECT_FALSE(cfg.validate().has_value());
  cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";

  cfg.params[DetectionConfig::KEY_PROVIDER] = "rocm";
  EXPECT_FALSE(cfg.validate().has_value());
  cfg.params[DetectionConfig::KEY_PROVIDER] = "auto";

  cfg.params[DetectionConfig::KEY_CONF_THRESHOLD] = "1.5";
  EXPECT_FALSE(cfg.validate().has_value());
  cfg.params[DetectionConfig::KEY_CONF_THRESHOLD] = "0.3";

  cfg.params[DetectionConfig::KEY_IOU_THRESHOLD] = "-0.1";
  EXPECT_FALSE(cfg.validate().has_value());
  cfg.params[DetectionConfig::KEY_IOU_THRESHOLD] = "0.4";

  cfg.params[DetectionConfig::KEY_MAX_BOXES] = "0";
  EXPECT_FALSE(cfg.validate().has_value());
  cfg.params[DetectionConfig::KEY_MAX_BOXES] = "100";
  EXPECT_TRUE(cfg.validate().has_value());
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

  const auto loaded =
      ConfigLoader::loadFromYamlFile<DetectionConfig>(tmp.string());
  ASSERT_TRUE(loaded.has_value());
  EXPECT_TRUE(loaded->validate().has_value());
  EXPECT_EQ(loaded->getBackendName(), "yolo");
  EXPECT_EQ(loaded->modelPath(), "dummy.onnx");
  EXPECT_EQ(loaded->device(), "cpu");
  ASSERT_TRUE(loaded->provider().has_value());
  EXPECT_EQ(*loaded->provider(), Provider::CPU);
  ASSERT_TRUE(loaded->confThreshold().has_value());
  EXPECT_FLOAT_EQ(*loaded->confThreshold(), 0.42F);
  ASSERT_TRUE(loaded->iouThreshold().has_value());
  EXPECT_FLOAT_EQ(*loaded->iouThreshold(), 0.55F);
  ASSERT_TRUE(loaded->maxNumberBoxes().has_value());
  EXPECT_EQ(*loaded->maxNumberBoxes(), 120);
  EXPECT_EQ(loaded->extraParam("output_format"), "end2end");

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
  DetectionConfig schema;
  schema.config_dir = dir.string();
  const auto loaded = ConfigLoader::load<DetectionConfig>(-1, schema);
  unsetenv("DET_BACKEND"); // NOLINT

  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->getBackendName(), "rfdetr");
  EXPECT_EQ(loaded->modelPath(), "rfdetr.onnx");
  ASSERT_TRUE(loaded->confThreshold().has_value());
  EXPECT_FLOAT_EQ(*loaded->confThreshold(), 0.6F);

  std::filesystem::remove_all(dir);
}

TEST(DetectionConfigTest, YamlMaxDetectionsDefaultAndAlias) {
  const DetectionConfig defaults;
  ASSERT_TRUE(defaults.maxNumberBoxes().has_value());
  EXPECT_EQ(*defaults.maxNumberBoxes(), 50);
  ASSERT_TRUE(defaults.maxDetections().has_value());
  EXPECT_EQ(*defaults.maxDetections(), 50);
  EXPECT_EQ(InferenceParams{}.max_number_boxes, 50);

  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "detcpp_max_dets_cfgs";
  std::filesystem::create_directories(tmp_dir);

  const auto omitted = tmp_dir / "config_yolo.yaml";
  {
    std::ofstream ofs(omitted);
    ofs << "backend: yolo\nmodel_path: dummy.onnx\n";
  }
  const auto cfg_default =
      ConfigLoader::loadFromYamlFile<DetectionConfig>(omitted.string());
  ASSERT_TRUE(cfg_default.has_value());
  EXPECT_TRUE(cfg_default->validate().has_value());
  EXPECT_EQ(*cfg_default->maxNumberBoxes(), 50);
  ASSERT_TRUE(cfg_default->inferenceParams().has_value());
  EXPECT_EQ(cfg_default->inferenceParams()->max_number_boxes, 50);

  const auto alias_yaml = tmp_dir / "config_alias.yaml";
  {
    std::ofstream ofs(alias_yaml);
    ofs << "backend: rfdetr\nmodel_path: dummy.onnx\nmax_detections: 15\n";
  }
  const auto cfg_alias =
      ConfigLoader::loadFromYamlFile<DetectionConfig>(alias_yaml.string());
  ASSERT_TRUE(cfg_alias.has_value());
  EXPECT_TRUE(cfg_alias->validate().has_value());
  EXPECT_EQ(*cfg_alias->maxNumberBoxes(), 15);
  EXPECT_EQ(*cfg_alias->maxDetections(), 15);
  EXPECT_EQ(cfg_alias->inferenceParams()->max_number_boxes, 15);

  const auto bad_yaml = tmp_dir / "config_bad.yaml";
  {
    std::ofstream ofs(bad_yaml);
    ofs << "backend: rfdetr\nmodel_path: dummy.onnx\nmax_detections: 0\n";
  }
  const auto cfg_bad =
      ConfigLoader::loadFromYamlFile<DetectionConfig>(bad_yaml.string());
  ASSERT_TRUE(cfg_bad.has_value());
  EXPECT_FALSE(cfg_bad->validate().has_value());

  std::filesystem::remove_all(tmp_dir);
}

} // namespace detection_cpp
