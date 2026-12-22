#pragma once

#include "base_config.h"

/**
 * @class DemoConfig
 * @brief Demo implementation of BaseConfig for testing and demonstration.
 */
struct DemoConfig : public BaseConfig {
  enum BACKEND { DUMMY1, DUMMY2 };

  DemoConfig() {
    this->backend_env_key = "DEMO_BACKEND";
    this->default_backend = DUMMY1;
    this->current_backend = DUMMY1;
    this->config_dir = "configs";

    this->str_to_enum = {{"dummy1", DUMMY1}, {"dummy2", DUMMY2}};
    this->enum_to_str = {{DUMMY1, "dummy1"}, {DUMMY2, "dummy2"}};

    this->required_keys = {"model_path"};
    this->params = {{"confidence_threshold", "0.5"}, {"iou_threshold", "0.4"}};
  }
};
