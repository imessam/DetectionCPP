# C++ API Reference

## BaseConfig Struct
Defined in `base_config.h`.

### Attributes
- `int backend`: Active backend enum.
- `int default_backend`: Fallback backend enum.
- `std::string backend_env_key`: Env var to check for overrides.
- `std::string config_dir`: Path to scan for YAML files.
- `std::map<std::string, int> str_to_enum`: Name -> Enum map.
- `std::map<int, std::string> enum_to_str`: Enum -> Name map.

### Methods
- `std::string getBackendName()`: Returns the current backend's string name.
- `void setBackend(const std::string& name)`: Sets backend by name (matches against `str_to_enum`).

## ConfigLoader Class
Defined in `config_loader.h`.

### Methods
- `static void load(BaseConfig& config, int explicit_backend = -1)`: The main entry point for loading configuration.
- `static void loadFromYamlFile(BaseConfig& config, const std::string& yaml_path)`: Directly load from a specific file.

## DemoConfig
A ready-to-use example is provided in `demo_config.h`.
