# Config Library

A versatile configuration management library for C++ and Python. It supports hierarchical configuration loading from YAML files and environment variable overrides.

## Features
- **YAML Support**: Load configurations from structured YAML files.
- **Environment Overrides**: Easily override backend selections via environment variables.
- **Lowercase Matching**: Environment variable values are automatically lowercased to match configuration naming conventions.
- **Extensible**: Derive from `BaseConfig` to create custom module configurations.
- **Cross-Language**: Consistent API and behavior between C++ and Python.

## C++ Usage

### Custom Configuration
```cpp
#include "demo_config.h"
#include "config_loader.h"

DemoConfig config;
ConfigLoader::load(config); // Automatically picks backend from env or defaults
```

### Manual Backend Selection
```cpp
ConfigLoader::load(config, DemoConfig::DUMMY2);
```

## Python Usage

### Installation
Add the `python/src` directory to your `PYTHONPATH`:
```bash
export PYTHONPATH=$PYTHONPATH:/path/to/config/python/src
```

### Basic Usage
```python
from config import ConfigLoader, BaseConfig

class MyConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.backend_env_key = "MY_BACKEND"
        self.default_backend = 0
        self.str_to_enum = {"cpu": 0, "gpu": 1}
        self.enum_to_str = {0: "cpu", 1: "gpu"}
        self.config_dir = "configs"

config = MyConfig()
ConfigLoader.load(config)
```

## Documentation

Full documentation can be generated using MkDocs:
```bash
mkdocs serve
```