#include "detection_cpp/detector_factory.hpp"
#include "config_loader.h"
#include "detection_cpp/object_detection_rfdetr.hpp"
#include "detection_cpp/object_detection_yolo.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace detection_cpp {

namespace {

auto toLower(std::string str) -> std::string {
  std::ranges::transform(str, str.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return str;
}

auto registryMutex() -> std::mutex & {
  static std::mutex mtx;
  return mtx;
}

auto registry() -> std::map<std::string, DetectorFactory::CreatorFn> & {
  static std::map<std::string, DetectorFactory::CreatorFn> map =
      []() -> std::map<std::string, DetectorFactory::CreatorFn> {
    std::map<std::string, DetectorFactory::CreatorFn> init;
    init.emplace(
        "yolo",
        [](const DetectionConfig &cfg) -> std::unique_ptr<ObjectDetectionBase> {
          return std::make_unique<ObjectDetectionYolo>(cfg);
        });
    init.emplace(
        "rfdetr",
        [](const DetectionConfig &cfg) -> std::unique_ptr<ObjectDetectionBase> {
          return std::make_unique<ObjectDetectionRfdetr>(cfg);
        });
    return init;
  }();
  return map;
}

void ensureBackendRegisteredInConfig(DetectionConfig &config,
                                     const std::string &backend_name) {
  if (!config.str_to_enum.contains(backend_name)) {
    int next_id = 0;
    for (const auto &entry : config.str_to_enum) {
      next_id = std::max(next_id, entry.second + 1);
    }
    config.str_to_enum[backend_name] = next_id;
    config.enum_to_str[next_id] = backend_name;
  }
  config.setBackend(backend_name);
}

} // namespace

void DetectorFactory::registerBackend(const std::string &name,
                                      CreatorFn creator) {
  const std::string key = toLower(name);
  if (key.empty() || !creator) {
    throw std::invalid_argument(
        "DetectorFactory::registerBackend requires a non-empty name and valid creator");
  }
  const std::scoped_lock lock(registryMutex());
  registry()[key] = std::move(creator);
}

auto DetectorFactory::registeredBackends() -> std::vector<std::string> {
  const std::scoped_lock lock(registryMutex());
  std::vector<std::string> names;
  names.reserve(registry().size());
  for (const auto &entry : registry()) {
    names.push_back(entry.first);
  }
  return names;
}

auto DetectorFactory::create(const DetectionConfig &config)
    -> std::unique_ptr<ObjectDetectionBase> {
  config.validate();
  const std::string backend_name = toLower(config.getBackendName());

  CreatorFn creator;
  {
    const std::scoped_lock lock(registryMutex());
    auto iter = registry().find(backend_name);
    if (iter == registry().end()) {
      throw std::invalid_argument(
          "DetectorFactory: unknown backend '" + backend_name + "'");
    }
    creator = iter->second;
  }
  return creator(config);
}

auto DetectorFactory::createFromYaml(const std::string &yaml_path)
    -> std::unique_ptr<ObjectDetectionBase> {
  if (!std::filesystem::exists(yaml_path)) {
    throw std::runtime_error("DetectorFactory: YAML config file not found: " +
                             yaml_path);
  }

  // Peek backend key so custom registered backends work cleanly with DetectionConfig
  YAML::Node root = YAML::LoadFile(yaml_path);
  std::string backend_name;
  if (root["backend"] && root["backend"].IsScalar()) {
    backend_name = toLower(root["backend"].as<std::string>());
  } else {
    backend_name = toLower(ConfigLoader::extractBackendFromFileName(yaml_path));
  }

  DetectionConfig config;
  ensureBackendRegisteredInConfig(config, backend_name);
  ConfigLoader::loadFromYamlFile(config, yaml_path);
  config.setBackend(backend_name);

  return create(config);
}

auto DetectorFactory::createFromEnv(const std::string &config_dir)
    -> std::unique_ptr<ObjectDetectionBase> {
  DetectionConfig config;
  if (!config_dir.empty()) {
    config.config_dir = config_dir;
  }
  ConfigLoader::load(config);
  return create(config);
}

} // namespace detection_cpp
