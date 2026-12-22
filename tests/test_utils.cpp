#include "detection_cpp/utils.hpp"
#include "detection_cv.hpp"
#include <filesystem>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace detection_cpp {

TEST(UtilsTest, LetterboxAndFloatUnletterbox) {
  cv::Mat img(100, 200, CV_8UC3, cv::Scalar(0, 0, 255));
  cv::Mat out;
  PreprocessContext ctx;
  letterBox(img, out, cv::Size(640, 640), ctx);

  EXPECT_EQ(out.cols, 640);
  EXPECT_EQ(out.rows, 640);
  const cv::Rect2f box =
      scaleBoxFromLetterbox(0.0F, 160.0F, 640.0F, 480.0F, ctx);
  EXPECT_NEAR(box.x, 0.0F, 1e-2F);
  EXPECT_NEAR(box.y, 0.0F, 1e-2F);
  EXPECT_NEAR(box.width, 200.0F, 1e-1F);
  EXPECT_NEAR(box.height, 100.0F, 1e-1F);
}

TEST(UtilsTest, NmsAndBoxConversions) {
  std::vector<cv::Rect2f> boxes = {{0, 0, 100, 100}, {5, 5, 100, 100}, {300, 300, 50, 50}};
  std::vector<float> scores = {0.9F, 0.6F, 0.8F};
  std::vector<int> kept;
  nmsBoxes(boxes, scores, 0.25F, 0.45F, kept);
  ASSERT_EQ(kept.size(), 2U);
  EXPECT_EQ(kept[0], 0);
  EXPECT_EQ(kept[1], 2);

  cv::Mat in = (cv::Mat_<float>(1, 4) << 0.5F, 0.5F, 0.2F, 0.4F);
  cv::Mat xywh, xyxy;
  boxCxcywhToXywh(in, xywh);
  boxCxcywhToXyxyn(in, xyxy);
  EXPECT_NEAR(xywh.at<float>(0, 0), 0.4F, 1e-6F);
  EXPECT_NEAR(xyxy.at<float>(0, 2), 0.6F, 1e-6F);
}

TEST(UtilsTest, DrawAndSaveWithMask) {
  cv::Mat img(64, 64, CV_8UC3, cv::Scalar(10, 10, 10));
  detectiondata::Detection det;
  det.class_id = 0;
  det.conf = 0.88F;
  det.box = detectiondata::BoundingBox(8, 8, 40, 40);
  cv::Mat mask = cv::Mat::zeros(64, 64, CV_8UC1);
  mask(cv::Rect(16, 16, 20, 20)).setTo(255);
  det.mask = detectiondata::maskFromCvMat(mask);

  const auto out =
      std::filesystem::temp_directory_path() / "detcpp_util_out" / "out.jpg";
  EXPECT_NO_THROW(saveDetections(img, {det}, out.string(), {"person"}));
  EXPECT_TRUE(std::filesystem::exists(out));
  std::filesystem::remove_all(out.parent_path());
}

} // namespace detection_cpp
