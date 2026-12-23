#include "config_loader.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

auto ConfigLoader::extractBackendFromFileName(const std::string &yaml_path)
    -> std::string {

  std::cout << "ConfigLoader :: Extracting backend from file name: "
            << yaml_path << "\n";

  if (yaml_path.find("config_") == std::string::npos ||
      yaml_path.find(".yaml") == std::string::npos) {
    throw std::runtime_error("ConfigLoader :: Invalid YAML file name format");
  }

  std::string filename = yaml_path.substr(yaml_path.find_last_of('/') + 1);
  std::string filename_without_ext = filename.substr(0, filename.find('.'));
  std::string backend_name =
      filename_without_ext.substr(filename_without_ext.find('_') + 1);

  std::cout << "ConfigLoader :: Backend name: " << backend_name << "\n";
  return backend_name;
}

void ConfigLoader::loadFromYamlFile(BaseConfig &config,
                                    const std::string &yaml_path) {

  std::cout << "ConfigLoader :: Loading YAML file: " << yaml_path << "\n";

  try {
    YAML::Node node = YAML::LoadFile(yaml_path);
    std::string backend_name;

    if (node["backend"] && node["backend"].IsScalar()) {
      backend_name = node["backend"].as<std::string>();
      std::transform(backend_name.begin(), backend_name.end(),
                     backend_name.begin(), [](unsigned char chr) {
                       return static_cast<char>(std::tolower(chr));
                     });
    } else {
      backend_name = extractBackendFromFileName(yaml_path);
    }

    std::cout << "ConfigLoader :: Backend name: " << backend_name << "\n";
    config.setBackend(backend_name);

    _fromYaml(config, node);
  } catch (const std::exception &e) {
    std::cerr << "ConfigLoader :: Error loading YAML " << yaml_path << ": "
              << e.what() << ". Using defaults." << "\n";
  }
}

void ConfigLoader::load(BaseConfig &config, int explicit_backend) {

  std::cout << "ConfigLoader :: Loading config for backend: "
            << explicit_backend << "\n";

  std::string config_dir = config.config_dir;

  std::string backend_name = config.getBackendName(explicit_backend);
  if (backend_name.empty()) {
    std::cout << "ConfigLoader :: Backend name is empty, getting from env"
              << '\n';
    backend_name =
        _getEnv(config.backend_env_key, config.getDefaultBackendName());
    std::cout << "ConfigLoader :: Backend name: " << backend_name << '\n';
  }

  std::string target_prefix = "config_" + backend_name;
  std::string target_ext = ".yaml";
  std::string yaml_path;

  try {
    if (std::filesystem::exists(config_dir)) {
      for (const auto &entry :
           std::filesystem::directory_iterator(config_dir)) {
        if (entry.is_regular_file()) {
          std::string filename = entry.path().filename().string();
          if (filename.starts_with(target_prefix) &&
              filename.size() >= target_ext.size() &&
              filename.ends_with(target_ext)) {
            yaml_path = entry.path().string();
            break;
          }
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "ConfigLoader :: Error scanning configs dir: " << e.what()
              << '\n';
  }

  if (yaml_path.empty()) {
    std::cerr << "ConfigLoader :: Could not find config file for backend "
              << backend_name << " in " << config_dir << ". Using defaults."
              << '\n';
    config.setBackend(backend_name);
    return;
  }

  std::cout << "ConfigLoader :: Loading " << yaml_path << " for backend "
            << backend_name << '\n';

  loadFromYamlFile(config, yaml_path);
  config.setBackend(backend_name);
}

void ConfigLoader::_fromYaml(BaseConfig &config, const YAML::Node &node) {

  std::cout << "ConfigLoader :: Loading YAML from node" << '\n';

  auto node_to_string = [](const YAML::Node &n) -> std::string {
    if (n.IsScalar()) {
      return n.as<std::string>();
    }
    std::stringstream ss_node;
    ss_node << n;
    return ss_node.str();
  };

  for (const auto &key : config.required_keys) {
    if (node[key]) {
      config.params[key] = node_to_string(node[key]);
    } else {
      throw std::runtime_error("ConfigLoader :: required key '" + key +
                               "' is missing");
    }
  }

  for (auto &pair : config.params) {
    bool is_required = false;
    for (const auto &req_key : config.required_keys) {
      if (req_key == pair.first) {
        is_required = true;
        break;
      }
    }
    if (is_required) {
      continue;
    }
    if (node[pair.first]) {
      config.params[pair.first] = node_to_string(node[pair.first]);
    }
  }

  for (YAML::const_iterator it = node.begin(); it != node.end(); ++it) {
    auto key = it->first.as<std::string>();
    if (!config.params.contains(key) && key != "backend") {
      config.extra_params[key] = node_to_string(it->second);
    }
  }

  std::cout << "ConfigLoader :: YAML loaded successfully" << '\n';
}

auto ConfigLoader::_getEnv(const std::string &key,
                           const std::string &default_value) -> std::string {

  std::cout << "ConfigLoader :: Getting env var: " << key << '\n';

  if (key.empty()) {
    return default_value;
  }
  const char *val = std::getenv(key.c_str()); // NOLINT(concurrency-mt-unsafe)
  if (val == nullptr) {
    return default_value;
  }

  std::string env_val(val);
  std::transform(env_val.begin(), env_val.end(), env_val.begin(),
                 [](unsigned char val_char) -> unsigned char {
                   return static_cast<unsigned char>(std::tolower(val_char));
                 });

  std::cout << "ConfigLoader :: Env var: " << key << " = " << env_val << '\n';
  return env_val;
}
