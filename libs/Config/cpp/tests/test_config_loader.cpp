#include "config_loader.h"
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>

struct TestConfig : public BaseConfig {
  enum class BACKEND : std::uint8_t { VAL1, VAL2 };
  TestConfig() {
    this->str_to_enum = {{"val1", static_cast<int>(BACKEND::VAL1)},
                         {"val2", static_cast<int>(BACKEND::VAL2)}};
    this->enum_to_str = {{static_cast<int>(BACKEND::VAL1), "val1"},
                         {static_cast<int>(BACKEND::VAL2), "val2"}};
    this->backend_env_key = "TEST_BACKEND";
    this->default_backend = static_cast<int>(BACKEND::VAL1);
    this->current_backend = static_cast<int>(BACKEND::VAL1);
    this->params = {{"dummy_key", "default_val"}};
    this->config_dir = "configs";
  }
};

class ConfigLoaderTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Clear environment variables before each test
    unsetenv("TEST_BACKEND"); // NOLINT
  }
};

TEST_F(ConfigLoaderTest, DefaultValues) {
  TestConfig config;
  EXPECT_EQ(config.params["dummy_key"], "default_val");
}

TEST_F(ConfigLoaderTest, BackendSelection) {
  TestConfig config;
  setenv(config.backend_env_key.c_str(), "val2", 1); // NOLINT

  // Note: load() will try to scan config_dir for config_val2.yaml
  // but it should handle the case where it's missing and just set the backend.
  ConfigLoader::load(config);

  EXPECT_EQ(config.current_backend,
            static_cast<int>(TestConfig::BACKEND::VAL2));

  setenv(config.backend_env_key.c_str(), "val1", 1); // NOLINT
  ConfigLoader::load(config);
  EXPECT_EQ(config.current_backend,
            static_cast<int>(TestConfig::BACKEND::VAL1));
}

TEST_F(ConfigLoaderTest, YamlValuesLoaded) {
  TestConfig config;
  setenv(config.backend_env_key.c_str(), "val2", 1); // NOLINT

  ConfigLoader::load(config);

  // Verify the YAML file was loaded and overrode the default value
  EXPECT_EQ(config.params["dummy_key"], "yaml_val2_override");
  EXPECT_EQ(config.current_backend,
            static_cast<int>(TestConfig::BACKEND::VAL2));
}