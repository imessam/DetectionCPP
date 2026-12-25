#include "detection_cpp/utils.hpp"
#include "detection_cv.hpp"
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace detection_cpp {

TEST(UtilsTest, LoadClassNamesHandlesCrlfAndBlankLines) {
  const auto tmp =
      std::filesystem::temp_directory_path() / "detcpp_class_names.txt";
  {
    std::ofstream ofs(tmp, std::ios::binary);
    ofs << "person\r\n\nbicycle\ncar\r\n";
  }
  const auto names = DetectionUtils::loadClassNames(tmp.string());
  ASSERT_TRUE(names.has_value());
  ASSERT_EQ(names->size(), 3U);
  EXPECT_EQ((*names)[0], "person");
  EXPECT_EQ((*names)[1], "bicycle");
  EXPECT_EQ((*names)[2], "car");
  std::filesystem::remove(tmp);

  const auto empty = DetectionUtils::loadClassNames("");
  ASSERT_TRUE(empty.has_value());
  EXPECT_TRUE(empty->empty());

  const auto missing =
      DetectionUtils::loadClassNames("/tmp/detcpp_no_such_labels_file.txt");
  EXPECT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error(), DetectionError::FileNotFound);
}

TEST(UtilsTest, DrawAndSaveWithMask) {
  const cv::Mat img(64, 64, CV_8UC3, cv::Scalar(10, 10, 10));
  detectiondata::Detection det;
  det.class_id = 0;
  det.conf = 0.88F;
  det.box = detectiondata::BoundingBox(8, 8, 40, 40);
  cv::Mat mask = cv::Mat::zeros(64, 64, CV_8UC1);
  mask(cv::Rect(16, 16, 20, 20)).setTo(255);
  const auto mask_res = detectiondata::DetectionCv::maskFromCvMat(mask);
  ASSERT_TRUE(mask_res.has_value());
  det.mask = *mask_res;

  const auto out =
      std::filesystem::temp_directory_path() / "detcpp_util_out" / "out.jpg";
  const auto save_res =
      DetectionUtils::saveDetections(img, {det}, out.string(), {"person"});
  ASSERT_TRUE(save_res.has_value());
  EXPECT_TRUE(std::filesystem::exists(out));
  std::filesystem::remove_all(out.parent_path());
}

} // namespace detection_cpp
