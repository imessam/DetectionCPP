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
#include <vector>

namespace detection_cpp {

namespace {

void appendVarint(std::string &out, uint64_t val) {
  while (val >= 0x80) {
    out.push_back(static_cast<char>((val & 0x7F) | 0x80));
    val >>= 7;
  }
  out.push_back(static_cast<char>(val));
}

void appendTag(std::string &out, uint32_t field_num, uint32_t wire_type) {
  appendVarint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void appendBytes(std::string &out, uint32_t field_num,
                 const std::string &data) {
  appendTag(out, field_num, 2);
  appendVarint(out, data.size());
  out.append(data);
}

void appendInt64(std::string &out, uint32_t field_num, int64_t val) {
  appendTag(out, field_num, 0);
  appendVarint(out, static_cast<uint64_t>(val));
}

auto encodeValueInfo(const std::string &name, int32_t elem_type,
                     const std::vector<int64_t> &dims) -> std::string {
  std::string shape_msg;
  for (int64_t d : dims) {
    std::string dim_msg;
    appendInt64(dim_msg, 1, d);
    appendBytes(shape_msg, 1, dim_msg);
  }
  std::string tt;
  appendInt64(tt, 1, elem_type);
  appendBytes(tt, 2, shape_msg);
  std::string t;
  appendBytes(t, 1, tt);
  std::string vi;
  appendBytes(vi, 1, name);
  appendBytes(vi, 2, t);
  return vi;
}

auto encodeTensor(const std::string &name, int32_t elem_type,
                  const std::vector<int64_t> &dims,
                  const std::vector<float> &vals) -> std::string {
  std::string t;
  for (int64_t d : dims) {
    appendInt64(t, 1, d);
  }
  appendInt64(t, 2, elem_type);
  appendBytes(t, 8, name);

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
  appendBytes(t, 9, raw);
  return t;
}

auto encodeIdentity(const std::string &in_name, const std::string &out_name)
    -> std::string {
  std::string node;
  appendBytes(node, 1, in_name);
  appendBytes(node, 2, out_name);
  appendBytes(node, 4, "Identity");
  return node;
}

auto saveModel(const std::string &filename, const std::string &graph)
    -> std::filesystem::path {
  std::string opset;
  appendBytes(opset, 1, "");
  appendInt64(opset, 2, 17);
  std::string model;
  appendInt64(model, 1, 8);
  appendBytes(model, 7, graph);
  appendBytes(model, 8, opset);
  auto path = std::filesystem::temp_directory_path() / filename;
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
  return path;
}

auto writeYoloModel(const std::string &filename, bool end2end, bool fp16)
    -> std::filesystem::path {
  const int32_t et = fp16 ? 10 : 1;
  std::string graph;
  appendBytes(graph, 1, encodeIdentity("out_init", "output0"));
  appendBytes(graph, 2, "detcpp_yolo");

  if (end2end) {
    std::vector<float> vals(10 * 6, 0.0F);
    vals[0] = 50.0F;
    vals[1] = 60.0F;
    vals[2] = 150.0F;
    vals[3] = 180.0F;
    vals[4] = 0.91F;
    vals[5] = 3.0F;
    appendBytes(graph, 5, encodeTensor("out_init", et, {1, 10, 6}, vals));
    appendBytes(graph, 12, encodeValueInfo("output0", et, {1, 10, 6}));
  } else {
    constexpr int num_attrs = 9; // 4 + 5 classes
    constexpr int num_preds = 10;
    std::vector<float> vals(num_attrs * num_preds, 0.0F);
    auto set = [&](int i, float cx, float cy, float w, float h, int c, float s) {
      vals[0 * num_preds + i] = cx;
      vals[1 * num_preds + i] = cy;
      vals[2 * num_preds + i] = w;
      vals[3 * num_preds + i] = h;
      vals[(4 + c) * num_preds + i] = s;
    };
    set(0, 320.0F, 320.0F, 100.0F, 80.0F, 1, 0.93F);
    set(1, 322.0F, 322.0F, 100.0F, 80.0F, 1, 0.72F); // duplicate -> suppressed
    set(2, 320.0F, 320.0F, 100.0F, 80.0F, 2, 0.84F); // distinct class -> kept
    appendBytes(graph, 5,
                encodeTensor("out_init", et, {1, num_attrs, num_preds}, vals));
    appendBytes(graph, 12,
                encodeValueInfo("output0", et, {1, num_attrs, num_preds}));
  }
  appendBytes(graph, 11, encodeValueInfo("images", et, {1, 3, 640, 640}));
  return saveModel(filename, graph);
}

auto writeRfdetrModel(const std::string &filename, int num_queries, bool fp16,
                      bool with_masks) -> std::filesystem::path {
  const int32_t et = fp16 ? 10 : 1;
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
  appendBytes(graph, 1, encodeIdentity("boxes_init", "dets"));
  appendBytes(graph, 1, encodeIdentity("logits_init", "labels"));
  if (with_masks) {
    appendBytes(graph, 1, encodeIdentity("masks_init", "masks"));
  }
  appendBytes(graph, 2, "detcpp_rfdetr");

  appendBytes(graph, 5,
              encodeTensor("boxes_init", et, {1, num_queries, 4}, boxes));
  appendBytes(graph, 5,
              encodeTensor("logits_init", et, {1, num_queries, num_classes},
                           logits));
  if (with_masks) {
    std::vector<float> masks(num_queries * 8 * 8, -2.0F);
    for (int r = 2; r < 6; ++r) {
      for (int c = 2; c < 6; ++c) {
        masks[r * 8 + c] = 3.0F;
      }
    }
    appendBytes(graph, 5,
                encodeTensor("masks_init", et, {1, num_queries, 8, 8}, masks));
  }

  appendBytes(graph, 11, encodeValueInfo("input", et, {1, 3, 64, 64}));
  appendBytes(graph, 12, encodeValueInfo("dets", et, {1, num_queries, 4}));
  appendBytes(graph, 12,
              encodeValueInfo("labels", et, {1, num_queries, num_classes}));
  if (with_masks) {
    appendBytes(graph, 12, encodeValueInfo("masks", et, {1, num_queries, 8, 8}));
  }
  return saveModel(filename, graph);
}

} // namespace

TEST(DetectorsTest, YoloNmsAndFp16ThroughFactory) {
  for (bool fp16 : {false, true}) {
    auto model_path = writeYoloModel(
        fp16 ? "detcpp_yolo_fp16.onnx" : "detcpp_yolo_fp32.onnx", false, fp16);

    DetectionConfig cfg;
    cfg.setBackend("yolo");
    cfg.params[DetectionConfig::KEY_MODEL_PATH] = model_path.string();
    cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";
    cfg.params[DetectionConfig::KEY_PROVIDER] = "cpu";

    auto detector = DetectorFactory::create(cfg);
    ASSERT_EQ(detector->backendName(), "yolo");
    ASSERT_EQ(detector->activeProvider(), "CPUExecutionProvider");

    cv::Mat img(640, 640, CV_8UC3, cv::Scalar(100, 100, 100));
    std::vector<detectiondata::Detection> dets;
    Timings timings;
    detector->predict(img, dets, timings);

    ASSERT_EQ(dets.size(), 2U);
    EXPECT_EQ(dets[0].class_id, 1);
    EXPECT_NEAR(dets[0].conf, 0.93F, 5e-3F);
    EXPECT_EQ(dets[1].class_id, 2);

    std::filesystem::remove(model_path);
  }
}

TEST(DetectorsTest, YoloEnd2EndThroughFactory) {
  auto model_path = writeYoloModel("detcpp_yolo_e2e.onnx", true, false);
  DetectionConfig cfg;
  cfg.setBackend("yolo");
  cfg.params[DetectionConfig::KEY_MODEL_PATH] = model_path.string();
  cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";

  auto detector = DetectorFactory::create(cfg);
  cv::Mat img(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  detector->predict(img, dets, timings);

  ASSERT_EQ(dets.size(), 1U);
  EXPECT_EQ(dets[0].class_id, 3);
  EXPECT_EQ(dets[0].box.x_left, 50);
  EXPECT_EQ(dets[0].box.width, 100);

  std::filesystem::remove(model_path);
}

TEST(DetectorsTest, Rfdetr200QueryAndFp16SegThroughEnvFactory) {
  auto det_path = writeRfdetrModel("detcpp_rfdetr_200q.onnx", 200, false, false);
  auto seg_path = writeRfdetrModel("detcpp_rfdetr_seg_fp16.onnx", 8, true, true);

  // 1. 200-query FP32 via createFromEnv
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

  cv::Mat img(64, 80, CV_8UC3, cv::Scalar(60, 60, 60));
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  det_model->predict(img, dets, timings);
  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 2);
  EXPECT_TRUE(dets[0].mask.empty());

  // 2. Pure FP16 segmentation via direct config
  DetectionConfig seg_cfg;
  seg_cfg.setBackend("rfdetr");
  seg_cfg.params[DetectionConfig::KEY_MODEL_PATH] = seg_path.string();
  seg_cfg.params[DetectionConfig::KEY_DEVICE] = "cpu";
  seg_cfg.params[DetectionConfig::KEY_CONF_THRESHOLD] = "0.5";
  auto seg_model = DetectorFactory::create(seg_cfg);

  std::vector<detectiondata::Detection> seg_dets;
  seg_model->predict(img, seg_dets, timings);
  ASSERT_EQ(seg_dets.size(), 2U);
  ASSERT_FALSE(seg_dets[0].mask.empty());
  EXPECT_EQ(seg_dets[0].mask.height, 64);
  EXPECT_EQ(seg_dets[0].mask.width, 80);
  EXPECT_GT(cv::countNonZero(detectiondata::maskToCvMatView(seg_dets[0].mask)), 0);

  // 3. Concurrent multi-threaded predict() on shared detector instance
  std::vector<std::thread> threads;
  std::vector<size_t> counts(4, 0);
  for (size_t t = 0; t < counts.size(); ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < 5; ++i) {
        std::vector<detectiondata::Detection> local_dets;
        Timings local_timings;
        seg_model->predict(img, local_dets, local_timings);
        counts[t] = local_dets.size();
      }
    });
  }
  for (auto &th : threads) {
    th.join();
  }
  for (size_t c : counts) {
    EXPECT_EQ(c, 2U);
  }

  std::filesystem::remove_all(dir);
  std::filesystem::remove(det_path);
  std::filesystem::remove(seg_path);
}

TEST(DetectorsTest, RealModelsViaEnvBackend) {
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
    void set(const char *val) const {
      setenv(key.c_str(), val, 1); // NOLINT
    }
    ~EnvGuard() {
      if (had_prev) {
        setenv(key.c_str(), prev_val.c_str(), 1); // NOLINT
      } else {
        unsetenv(key.c_str()); // NOLINT
      }
    }
  };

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

  cv::Mat img = cv::imread(image_path.string());
  ASSERT_FALSE(img.empty());

  EnvGuard guard("DET_BACKEND");

  // 1. DET_BACKEND=yolo
  guard.set("yolo");
  auto yolo = DetectorFactory::createFromEnv();
  ASSERT_NE(yolo, nullptr);
  EXPECT_EQ(yolo->backendName(), "yolo");
  EXPECT_EQ(yolo->defaultParams().max_number_boxes, 50);
  std::vector<detectiondata::Detection> yolo_dets;
  Timings yolo_timings;
  yolo->predict(img, yolo_dets, yolo_timings);
  ASSERT_GT(yolo_dets.size(), 0U);
  for (const auto &d : yolo_dets) {
    EXPECT_GT(d.conf, 0.0F);
    EXPECT_LE(d.conf, 1.0F);
    EXPECT_GE(d.class_id, 0);
    EXPECT_LT(d.class_id, 80);
    EXPECT_GT(d.box.width, 0);
    EXPECT_GT(d.box.height, 0);
    EXPECT_GE(d.normalized_box.x_left, 0.0F);
    EXPECT_LE(d.normalized_box.x_left, 1.0F);
    EXPECT_GE(d.normalized_box.y_top, 0.0F);
    EXPECT_LE(d.normalized_box.y_top, 1.0F);
  }
  std::vector<detectiondata::Detection> capped_dets;
  yolo->predict(img, capped_dets, yolo_timings, InferenceParams{0.25F, 0.45F, 3});
  EXPECT_EQ(capped_dets.size(), 3U);

  // 2. DET_BACKEND=rfdetr
  guard.set("rfdetr");
  auto rfdetr = DetectorFactory::createFromEnv();
  ASSERT_NE(rfdetr, nullptr);
  EXPECT_EQ(rfdetr->backendName(), "rfdetr");
  EXPECT_EQ(rfdetr->defaultParams().max_number_boxes, 50);
  std::vector<detectiondata::Detection> rf_dets;
  Timings rf_timings;
  rfdetr->predict(img, rf_dets, rf_timings);
  ASSERT_GT(rf_dets.size(), 0U);
  for (const auto &d : rf_dets) {
    EXPECT_GT(d.conf, 0.0F);
    EXPECT_LE(d.conf, 1.0F);
    EXPECT_GE(d.class_id, 0);
    EXPECT_GT(d.box.width, 0);
    EXPECT_GT(d.box.height, 0);
    EXPECT_GE(d.normalized_box.x_left, 0.0F);
    EXPECT_LE(d.normalized_box.x_left, 1.0F);
    EXPECT_GE(d.normalized_box.y_top, 0.0F);
    EXPECT_LE(d.normalized_box.y_top, 1.0F);
  }
}

TEST(DetectorsTest, MaxDetectionsFromYamlCapsBothBackends) {
  auto yolo_model = writeYoloModel("detcpp_yolo_cap.onnx", false, false);
  auto rf_model = writeRfdetrModel("detcpp_rf_cap.onnx", 16, false, false);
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
  EXPECT_EQ(yolo->defaultParams().max_number_boxes, 1);
  cv::Mat img(640, 640, CV_8UC3, cv::Scalar(100, 100, 100));
  std::vector<detectiondata::Detection> dets;
  Timings timings;
  yolo->predict(img, dets, timings);
  ASSERT_EQ(dets.size(), 1U);
  EXPECT_EQ(dets[0].class_id, 1);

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
  EXPECT_EQ(rfdetr->defaultParams().max_number_boxes, 1);
  rfdetr->predict(img, dets, timings);
  ASSERT_EQ(dets.size(), 1U);
  EXPECT_EQ(dets[0].class_id, 2);

  std::filesystem::remove_all(tmp_dir);
  std::filesystem::remove(yolo_model);
  std::filesystem::remove(rf_model);
}

} // namespace detection_cpp
