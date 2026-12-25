#include "detection_cpp/detector_factory.hpp"
#include "config_loader.h"
#include "detection_cpp/object_detection_rfdetr.hpp"
#include "detection_cpp/object_detection_yolo.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <logger.h>
#include <string>
#include <utility>
#include <yaml-cpp/yaml.h>

namespace detection_cpp {

auto DetectorFactory::toLowerAscii(std::string_view input) -> std::string {
  std::string out(input);
  std::ranges::transform(out, out.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

auto DetectorFactory::registry() -> RegistryState & {
  static RegistryState state;
  return state;
}

void DetectorFactory::RegistryState::ensureBuiltinsRegisteredLocked() {
  if (builtins_registered) {
    return;
  }
  creators.emplace(
      BACKEND_YOLO,
      [](const DetectionConfig &cfg)
          -> std::expected<std::unique_ptr<ObjectDetectionBase>,
                           DetectionError> {
        auto created = ObjectDetectionYolo::create(cfg);
        if (!created) {
          return std::unexpected(created.error());
        }
        return std::unique_ptr<ObjectDetectionBase>(std::move(*created));
      });
  creators.emplace(
      BACKEND_RFDETR,
      [](const DetectionConfig &cfg)
          -> std::expected<std::unique_ptr<ObjectDetectionBase>,
                           DetectionError> {
        auto created = ObjectDetectionRfdetr::create(cfg);
        if (!created) {
          return std::unexpected(created.error());
        }
        return std::unique_ptr<ObjectDetectionBase>(std::move(*created));
      });
  builtins_registered = true;
}

auto DetectorFactory::registerBackend(std::string_view name, CreatorFn creator)
    -> std::expected<void, DetectionError> {
  const std::string key = toLowerAscii(name);
  if (key.empty() || !creator) {
    logger::err(LOG_TAG)
        << "registerBackend requires a non-empty name and valid creator";
    return std::unexpected(DetectionError::InvalidBackend);
  }
  auto &state = registry();
  const std::scoped_lock lock(state.mtx);
  state.ensureBuiltinsRegisteredLocked();
  state.creators[key] = std::move(creator);
  return {};
}

auto DetectorFactory::registeredBackends() -> std::vector<std::string> {
  auto &state = registry();
  const std::scoped_lock lock(state.mtx);
  state.ensureBuiltinsRegisteredLocked();
  std::vector<std::string> names;
  names.reserve(state.creators.size());
  for (const auto &entry : state.creators) {
    names.push_back(entry.first);
  }
  return names;
}

auto DetectorFactory::create(const DetectionConfig &config)
    -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError> {
  if (const auto valid = config.validate(); !valid) {
    return std::unexpected(valid.error());
  }
  const std::string backend_name = toLowerAscii(config.getBackendName());

  CreatorFn creator;
  {
    auto &state = registry();
    const std::scoped_lock lock(state.mtx);
    state.ensureBuiltinsRegisteredLocked();
    auto iter = state.creators.find(backend_name);
    if (iter == state.creators.end()) {
      logger::err(LOG_TAG) << "Unknown backend '" << backend_name << "'";
      return std::unexpected(DetectionError::UnknownBackend);
    }
    creator = iter->second;
  }
  return creator(config);
}

auto DetectorFactory::createFromYaml(std::string_view yaml_path)
    -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError> {
  const std::string path_str(yaml_path);
  if (!std::filesystem::exists(path_str)) {
    logger::err(LOG_TAG) << "YAML config file not found: " << yaml_path;
    return std::unexpected(DetectionError::FileNotFound);
  }

  std::string backend_name;
  try {
    const YAML::Node root = YAML::LoadFile(path_str);
    if (root["backend"] && root["backend"].IsScalar()) {
      backend_name = toLowerAscii(root["backend"].as<std::string>());
    } else {
      const auto extracted = ConfigLoader::extractBackendFromFileName(yaml_path);
      if (!extracted) {
        logger::err(LOG_TAG)
            << "Failed to determine backend from YAML filename '" << yaml_path
            << "': " << ConfigLoader::errorToString(extracted.error());
        return std::unexpected(DetectionError::ConfigError);
      }
      backend_name = toLowerAscii(*extracted);
    }
  } catch (const YAML::Exception &exc) {
    logger::err(LOG_TAG) << "Failed to parse YAML '" << yaml_path
                         << "': " << exc.what();
    return std::unexpected(DetectionError::ConfigError);
  }

  DetectionConfig schema;
  schema.registerDynamicBackend(backend_name);
  auto loaded =
      ConfigLoader::loadFromYamlFile<DetectionConfig>(yaml_path, schema);
  if (!loaded) {
    logger::err(LOG_TAG) << "Failed to load YAML '" << yaml_path
                         << "': " << ConfigLoader::errorToString(loaded.error());
    return std::unexpected(DetectionError::ConfigError);
  }
  loaded->registerDynamicBackend(backend_name);
  return create(*loaded);
}

auto DetectorFactory::createFromEnv(std::string_view config_dir)
    -> std::expected<std::unique_ptr<ObjectDetectionBase>, DetectionError> {
  DetectionConfig schema;
  if (!config_dir.empty()) {
    schema.config_dir = std::string(config_dir);
  }
  auto loaded = ConfigLoader::load<DetectionConfig>(NO_EXPLICIT_BACKEND, schema);
  if (!loaded) {
    logger::err(LOG_TAG) << "Failed to load config from environment: "
                         << ConfigLoader::errorToString(loaded.error());
    return std::unexpected(DetectionError::ConfigError);
  }
  return create(*loaded);
}

} // namespace detection_cpp
