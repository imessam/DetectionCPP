#include "detection_cpp/detector_factory.hpp"
#include "detection_cv.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace detection_cpp {

class DetectorTestSupport {
public:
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

  [[nodiscard]] static auto writeYoloModel(const std::string &filename,
                                           bool end2end, bool fp16)
      -> std::filesystem::path {
    const int32_t elem_type = fp16 ? 10 : 1;
    std::string graph;
    graph.append(encodeFieldBytes(1, encodeIdentity("out_init", "output0")));
    graph.append(encodeFieldBytes(2, "detcpp_yolo"));

    if (end2end) {
      std::vector<float> vals(10 * 6, 0.0F);
      vals[0] = 50.0F;
      vals[1] = 60.0F;
      vals[2] = 150.0F;
      vals[3] = 180.0F;
      vals[4] = 0.91F;
      vals[5] = 3.0F;
      graph.append(
          encodeFieldBytes(5, encodeTensor("out_init", elem_type, {1, 10, 6}, vals)));
      graph.append(
          encodeFieldBytes(12, encodeValueInfo("output0", elem_type, {1, 10, 6})));
    } else {
      constexpr int num_attrs = 9;
      constexpr int num_preds = 10;
      std::vector<float> vals(num_attrs * num_preds, 0.0F);
      auto set = [&](int idx, float cx, float cy, float w, float h, int cls,
                     float score) {
        vals[0 * num_preds + idx] = cx;
        vals[1 * num_preds + idx] = cy;
        vals[2 * num_preds + idx] = w;
        vals[3 * num_preds + idx] = h;
        vals[(4 + cls) * num_preds + idx] = score;
      };
      set(0, 320.0F, 320.0F, 100.0F, 80.0F, 1, 0.93F);
      set(1, 322.0F, 322.0F, 100.0F, 80.0F, 1, 0.72F);
      set(2, 320.0F, 320.0F, 100.0F, 80.0F, 2, 0.84F);
      graph.append(encodeFieldBytes(
          5, encodeTensor("out_init", elem_type, {1, num_attrs, num_preds}, vals)));
      graph.append(encodeFieldBytes(
          12, encodeValueInfo("output0", elem_type, {1, num_attrs, num_preds})));
    }
    graph.append(
        encodeFieldBytes(11, encodeValueInfo("images", elem_type, {1, 3, 640, 640})));
    return saveModel(filename, graph);
  }

  [[nodiscard]] static auto writeRfdetrModel(const std::string &filename,
                                             int num_queries, bool fp16,
                                             bool with_masks)
      -> std::filesystem::path {
    const int32_t elem_type = fp16 ? 10 : 1;
    constexpr int num_classes = 5;
    std::vector<float> boxes(num_queries * 4, 0.0F);
    boxes[0] = 0.5F;
    boxes[1] = 0.5F;
    boxes[2] = 0.4F;
    boxes[3] = 0.2F;

    std::vector<float> logits(num_queries * num_classes, -15.0F);
    logits[0 * num_classes + 2] = 4.0F;
    logits[1 * num_classes + 4] = 2.5F;

    std::string graph;
    graph.append(encodeFieldBytes(1, encodeIdentity("boxes_init", "dets")));
    graph.append(encodeFieldBytes(1, encodeIdentity("logits_init", "labels")));
    if (with_masks) {
      graph.append(encodeFieldBytes(1, encodeIdentity("masks_init", "masks")));
    }
    graph.append(encodeFieldBytes(2, "detcpp_rfdetr"));

    graph.append(encodeFieldBytes(
        5, encodeTensor("boxes_init", elem_type, {1, num_queries, 4}, boxes)));
    graph.append(encodeFieldBytes(
        5, encodeTensor("logits_init", elem_type, {1, num_queries, num_classes},
                        logits)));
    if (with_masks) {
      std::vector<float> masks(num_queries * 8 * 8, -2.0F);
      for (int row = 2; row < 6; ++row) {
        for (int col = 2; col < 6; ++col) {
          masks[row * 8 + col] = 3.0F;
        }
      }
      graph.append(encodeFieldBytes(
          5, encodeTensor("masks_init", elem_type, {1, num_queries, 8, 8}, masks)));
    }

    graph.append(
        encodeFieldBytes(11, encodeValueInfo("input", elem_type, {1, 3, 64, 64})));
    graph.append(
        encodeFieldBytes(12, encodeValueInfo("dets", elem_type, {1, num_queries, 4})));
    graph.append(encodeFieldBytes(
        12, encodeValueInfo("labels", elem_type, {1, num_queries, num_classes})));
    if (with_masks) {
      graph.append(encodeFieldBytes(
          12, encodeValueInfo("masks", elem_type, {1, num_queries, 8, 8})));
    }
    return saveModel(filename, graph);
  }

private:
  [[nodiscard]] static auto encodeVarint(uint64_t val) -> std::string {
    std::string out;
    while (val >= 0x80) {
      out.push_back(static_cast<char>((val & 0x7F) | 0x80));
      val >>= 7;
    }
    out.push_back(static_cast<char>(val));
    return out;
  }

  [[nodiscard]] static auto encodeTag(uint32_t field_num, uint32_t wire_type)
      -> std::string {
    return encodeVarint((static_cast<uint64_t>(field_num) << 3) | wire_type);
  }

  [[nodiscard]] static auto encodeFieldBytes(uint32_t field_num,
                                             const std::string &data)
      -> std::string {
    std::string out = encodeTag(field_num, 2);
    out.append(encodeVarint(data.size()));
    out.append(data);
    return out;
  }

  [[nodiscard]] static auto encodeFieldInt64(uint32_t field_num, int64_t val)
      -> std::string {
    std::string out = encodeTag(field_num, 0);
    out.append(encodeVarint(static_cast<uint64_t>(val)));
    return out;
  }

  [[nodiscard]] static auto encodeValueInfo(const std::string &name,
                                            int32_t elem_type,
                                            const std::vector<int64_t> &dims)
      -> std::string {
    std::string shape_msg;
    for (int64_t dim : dims) {
      shape_msg.append(encodeFieldBytes(1, encodeFieldInt64(1, dim)));
    }
    std::string tensor_type = encodeFieldInt64(1, elem_type);
    tensor_type.append(encodeFieldBytes(2, shape_msg));
    std::string type_msg = encodeFieldBytes(1, tensor_type);
    std::string vi = encodeFieldBytes(1, name);
    vi.append(encodeFieldBytes(2, type_msg));
    return vi;
  }

  [[nodiscard]] static auto encodeTensor(const std::string &name,
                                         int32_t elem_type,
                                         const std::vector<int64_t> &dims,
                                         const std::vector<float> &vals)
      -> std::string {
    std::string tensor;
    for (int64_t dim : dims) {
      tensor.append(encodeFieldInt64(1, dim));
    }
    tensor.append(encodeFieldInt64(2, elem_type));
    tensor.append(encodeFieldBytes(8, name));

    std::string raw;
    if (elem_type == 10) {
      cv::Mat src(1, static_cast<int>(vals.size()), CV_32F,
                  const_cast<float *>(vals.data()));
      cv::Mat dst;
      cv::convertFp16(src, dst);
      raw.resize(vals.size() * sizeof(uint16_t));
      std::memcpy(raw.data(), dst.data, raw.size());
    } else {
      raw.resize(vals.size() * sizeof(float));
      std::memcpy(raw.data(), vals.data(), raw.size());
    }
    tensor.append(encodeFieldBytes(9, raw));
    return tensor;
  }

  [[nodiscard]] static auto encodeIdentity(const std::string &in_name,
                                           const std::string &out_name)
      -> std::string {
    std::string node = encodeFieldBytes(1, in_name);
    node.append(encodeFieldBytes(2, out_name));
    node.append(encodeFieldBytes(4, "Identity"));
    return node;
  }

  [[nodiscard]] static auto saveModel(const std::string &filename,
                                      const std::string &graph)
      -> std::filesystem::path {
    std::string opset = encodeFieldBytes(1, "");
    opset.append(encodeFieldInt64(2, 17));
    std::string model = encodeFieldInt64(1, 8);
    model.append(encodeFieldBytes(7, graph));
    model.append(encodeFieldBytes(8, opset));
    auto path = std::filesystem::temp_directory_path() / filename;
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
    return path;
  }
};

TEST(DetectorsTest, YoloNmsAndFp16ThroughFactory) {
  for (bool fp16 : {false, true}) {
    auto model_path = DetectorTestSupport::writeYoloModel(
        fp16 ? "detcpp_yolo_fp16.onnx" : "detcpp_yolo_fp32.onnx", false, fp16);

    DetectionConfig cfg;
    ASSERT_TRUE(cfg.setBackend("yolo").has_value());
    cfg.params[DetectionConfig::KEY_MODEL_PATH] = model_path.string();
    cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";
    cfg.params[DetectionConfig::KEY_PROVIDER] = "cpu";

    auto detector = DetectorFactory::create(cfg);
    ASSERT_TRUE(detector.has_value());
    ASSERT_EQ((*detector)->backendName(), "yolo");
    ASSERT_EQ((*detector)->activeProvider(), "CPUExecutionProvider");

    const cv::Mat img(640, 640, CV_8UC3, cv::Scalar(100, 100, 100));
    const auto pred = (*detector)->predict(img);
    ASSERT_TRUE(pred.has_value());
    ASSERT_EQ(pred->detections.size(), 2U);
    EXPECT_EQ(pred->detections[0].class_id, 1);
    EXPECT_NEAR(pred->detections[0].conf, 0.93F, 5e-3F);
    EXPECT_EQ(pred->detections[1].class_id, 2);

    std::filesystem::remove(model_path);
  }
}

TEST(DetectorsTest, YoloEnd2EndThroughFactory) {
  auto model_path =
      DetectorTestSupport::writeYoloModel("detcpp_yolo_e2e.onnx", true, false);
  DetectionConfig cfg;
  ASSERT_TRUE(cfg.setBackend("yolo").has_value());
  cfg.params[DetectionConfig::KEY_MODEL_PATH] = model_path.string();
  cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";

  auto detector = DetectorFactory::create(cfg);
  ASSERT_TRUE(detector.has_value());
  const cv::Mat img(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  const auto pred = (*detector)->predict(img);
  ASSERT_TRUE(pred.has_value());
  ASSERT_EQ(pred->detections.size(), 1U);
  EXPECT_EQ(pred->detections[0].class_id, 3);
  EXPECT_EQ(pred->detections[0].box.x_left, 50);
  EXPECT_EQ(pred->detections[0].box.width, 100);

  std::filesystem::remove(model_path);
}

TEST(DetectorsTest, Rfdetr200QueryAndFp16SegThroughEnvFactory) {
  auto det_path = DetectorTestSupport::writeRfdetrModel("detcpp_rfdetr_200q.onnx",
                                                        200, false, false);
  auto seg_path = DetectorTestSupport::writeRfdetrModel(
      "detcpp_rfdetr_seg_fp16.onnx", 8, true, true);

  auto dir = std::filesystem::temp_directory_path() / "detcpp_rf_env";
  std::filesystem::create_directories(dir);
  {
    std::ofstream ofs(dir / "config_rfdetr.yaml");
    ofs << "backend: rfdetr\n"
        << "model_path: " << det_path.string() << "\n"
        << "device: cpu\n"
        << "conf_threshold: 0.5\n";
  }
  setenv("DET_BACKEND", "rfdetr", 1); // NOLINT
  auto det_model = DetectorFactory::createFromEnv(dir.string());
  unsetenv("DET_BACKEND"); // NOLINT
  ASSERT_TRUE(det_model.has_value());

  const cv::Mat img(64, 80, CV_8UC3, cv::Scalar(60, 60, 60));
  const auto det_pred = (*det_model)->predict(img);
  ASSERT_TRUE(det_pred.has_value());
  ASSERT_EQ(det_pred->detections.size(), 2U);
  EXPECT_EQ(det_pred->detections[0].class_id, 2);
  EXPECT_TRUE(det_pred->detections[0].mask.empty());

  DetectionConfig seg_cfg;
  ASSERT_TRUE(seg_cfg.setBackend("rfdetr").has_value());
  seg_cfg.params[DetectionConfig::KEY_MODEL_PATH] = seg_path.string();
  seg_cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";
  seg_cfg.params[DetectionConfig::KEY_CONF_THRESHOLD] = "0.5";
  auto seg_model = DetectorFactory::create(seg_cfg);
  ASSERT_TRUE(seg_model.has_value());

  const auto seg_pred = (*seg_model)->predict(img);
  ASSERT_TRUE(seg_pred.has_value());
  ASSERT_EQ(seg_pred->detections.size(), 2U);
  ASSERT_FALSE(seg_pred->detections[0].mask.empty());
  EXPECT_EQ(seg_pred->detections[0].mask.height, 64);
  EXPECT_EQ(seg_pred->detections[0].mask.width, 80);
  const auto mask_view =
      detectiondata::DetectionCv::maskToCvMatView(seg_pred->detections[0].mask);
  ASSERT_TRUE(mask_view.has_value());
  EXPECT_GT(cv::countNonZero(*mask_view), 0);

  std::vector<std::thread> threads;
  std::vector<size_t> counts(4, 0);
  for (size_t thr_idx = 0; thr_idx < counts.size(); ++thr_idx) {
    threads.emplace_back([&, thr_idx]() {
      for (int iter = 0; iter < 5; ++iter) {
        const auto local = (*seg_model)->predict(img);
        if (local) {
          counts[thr_idx] = local->detections.size();
        }
      }
    });
  }
  for (auto &thr : threads) {
    thr.join();
  }
  for (size_t count : counts) {
    EXPECT_EQ(count, 2U);
  }

  std::filesystem::remove_all(dir);
  std::filesystem::remove(det_path);
  std::filesystem::remove(seg_path);
}

TEST(DetectorsTest, RealModelsViaEnvBackend) {
#ifdef SOURCE_ROOT_DETECTION
  const std::filesystem::path root(DETCPP_XSTR(SOURCE_ROOT_DETECTION));
#else
  const std::filesystem::path root(".");
#endif
  const auto yolo_model = root / "models" / "onnx" / "yolo11n.onnx";
  const auto rfdetr_model = root / "models" / "onnx" / "rf-detr-nano.onnx";
  const auto image_path = root / "assets" / "drone_street.jpg";

  if (!std::filesystem::exists(yolo_model) ||
      !std::filesystem::exists(rfdetr_model) ||
      !std::filesystem::exists(image_path)) {
    GTEST_SKIP() << "Real ONNX models or drone_street.jpg not staged locally.";
  }

  const cv::Mat img = cv::imread(image_path.string());
  ASSERT_FALSE(img.empty());

  DetectorTestSupport::EnvGuard guard("DET_BACKEND");

  guard.set("yolo");
  auto yolo = DetectorFactory::createFromEnv();
  ASSERT_TRUE(yolo.has_value());
  EXPECT_EQ((*yolo)->backendName(), "yolo");
  EXPECT_EQ((*yolo)->defaultParams().max_number_boxes, 50);
  const auto yolo_pred = (*yolo)->predict(img);
  ASSERT_TRUE(yolo_pred.has_value());
  ASSERT_GT(yolo_pred->detections.size(), 0U);
  for (const auto &det : yolo_pred->detections) {
    EXPECT_GT(det.conf, 0.0F);
    EXPECT_LE(det.conf, 1.0F);
    EXPECT_GE(det.class_id, 0);
    EXPECT_LT(det.class_id, 80);
    EXPECT_GT(det.box.width, 0);
    EXPECT_GT(det.box.height, 0);
    EXPECT_GE(det.normalized_box.x_left, 0.0F);
    EXPECT_LE(det.normalized_box.x_left, 1.0F);
    EXPECT_GE(det.normalized_box.y_top, 0.0F);
    EXPECT_LE(det.normalized_box.y_top, 1.0F);
  }
  const auto capped =
      (*yolo)->predict(img, InferenceParams{0.25F, 0.45F, 3});
  ASSERT_TRUE(capped.has_value());
  EXPECT_EQ(capped->detections.size(), 3U);

  guard.set("rfdetr");
  auto rfdetr = DetectorFactory::createFromEnv();
  ASSERT_TRUE(rfdetr.has_value());
  EXPECT_EQ((*rfdetr)->backendName(), "rfdetr");
  EXPECT_EQ((*rfdetr)->defaultParams().max_number_boxes, 50);
  const auto rf_pred = (*rfdetr)->predict(img);
  ASSERT_TRUE(rf_pred.has_value());
  ASSERT_GT(rf_pred->detections.size(), 0U);
  for (const auto &det : rf_pred->detections) {
    EXPECT_GT(det.conf, 0.0F);
    EXPECT_LE(det.conf, 1.0F);
    EXPECT_GE(det.class_id, 0);
    EXPECT_GT(det.box.width, 0);
    EXPECT_GT(det.box.height, 0);
    EXPECT_GE(det.normalized_box.x_left, 0.0F);
    EXPECT_LE(det.normalized_box.x_left, 1.0F);
    EXPECT_GE(det.normalized_box.y_top, 0.0F);
    EXPECT_LE(det.normalized_box.y_top, 1.0F);
  }
}

TEST(DetectorsTest, MaxDetectionsFromYamlCapsBothBackends) {
  auto yolo_model =
      DetectorTestSupport::writeYoloModel("detcpp_yolo_cap.onnx", false, false);
  auto rf_model = DetectorTestSupport::writeRfdetrModel("detcpp_rf_cap.onnx", 16,
                                                        false, false);
  auto tmp_dir = std::filesystem::temp_directory_path() / "detcpp_yaml_cap";
  std::filesystem::create_directories(tmp_dir);

  auto yolo_yaml = tmp_dir / "config_yolo.yaml";
  {
    std::ofstream ofs(yolo_yaml);
    ofs << "backend: yolo\n"
        << "model_path: " << yolo_model.string() << "\n"
        << "device: cpu\n"
        << "max_number_boxes: 1\n";
  }
  auto yolo = DetectorFactory::createFromYaml(yolo_yaml.string());
  ASSERT_TRUE(yolo.has_value());
  EXPECT_EQ((*yolo)->defaultParams().max_number_boxes, 1);
  const cv::Mat img(640, 640, CV_8UC3, cv::Scalar(100, 100, 100));
  const auto yolo_pred = (*yolo)->predict(img);
  ASSERT_TRUE(yolo_pred.has_value());
  ASSERT_EQ(yolo_pred->detections.size(), 1U);
  EXPECT_EQ(yolo_pred->detections[0].class_id, 1);

  auto rf_yaml = tmp_dir / "config_rfdetr.yaml";
  {
    std::ofstream ofs(rf_yaml);
    ofs << "backend: rfdetr\n"
        << "model_path: " << rf_model.string() << "\n"
        << "device: cpu\n"
        << "conf_threshold: 0.5\n"
        << "max_detections: 1\n";
  }
  auto rfdetr = DetectorFactory::createFromYaml(rf_yaml.string());
  ASSERT_TRUE(rfdetr.has_value());
  EXPECT_EQ((*rfdetr)->defaultParams().max_number_boxes, 1);
  const auto rf_pred = (*rfdetr)->predict(img);
  ASSERT_TRUE(rf_pred.has_value());
  ASSERT_EQ(rf_pred->detections.size(), 1U);
  EXPECT_EQ(rf_pred->detections[0].class_id, 2);

  std::filesystem::remove_all(tmp_dir);
  std::filesystem::remove(yolo_model);
  std::filesystem::remove(rf_model);
}

} // namespace detection_cpp
