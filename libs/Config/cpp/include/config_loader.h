#pragma once
#include "base_config.h"
#include <string>
#include <yaml-cpp/yaml.h>

/**
 * @class ConfigLoader
 * @brief Utility class to load generic configurations.
 *
 * This class handles loading configuration items from YAML files
 * and environment variables. It populates any configuration object
 * that inherits from the `BaseConfig` pattern.
 */
class ConfigLoader {
public:
  /**
   * @brief Extracts the backend name from a YAML file.
   *
   * @param yaml_path Path to the YAML file.
   */
  static auto extractBackendFromFileName(const std::string &yaml_path)
      -> std::string;

  /**
   * @brief Loads a configuration from a specified YAML file.
   *
   * @param config The BaseConfig object to populate.
   * @param yaml_path Path to the YAML file.
   */
  static void loadFromYamlFile(BaseConfig &config,
                               const std::string &yaml_path);

  /**
   * @brief Dynamically loads the current configuration prioritizing the
   * backend.
   *
   * Determines the backend name from the provided argument, or from
   * the environment variable specified in `config.backend_env_key`.
   * Searches for `config_<backend>.yaml` in `config.config_dir` and parses it.
   *
   * @param config The BaseConfig object to populate.
   * @param explicit_backend Optional hardcoded backend use.
   */
  static void load(BaseConfig &config, int explicit_backend = -1);

private:
  /**
   * @brief Parses a YAML node into the configuration object.
   *
   * @param config The BaseConfig object to populate.
   * @param node The YAML node.
   */
  static void _fromYaml(BaseConfig &config, const YAML::Node &node);

  static auto _getEnv(const std::string &key,
                      const std::string &default_value = "") -> std::string;
};
