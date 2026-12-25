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
  const auto names = loadClassNames(tmp.string());
  ASSERT_EQ(names.size(), 3U);
  EXPECT_EQ(names[0], "person");
  EXPECT_EQ(names[1], "bicycle");
  EXPECT_EQ(names[2], "car");
  std::filesystem::remove(tmp);

  EXPECT_TRUE(loadClassNames("").empty());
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
