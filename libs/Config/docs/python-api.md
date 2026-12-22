# Python API Reference

The Python implementation mirrors the C++ API for consistency.

## BaseConfig Class
Found in `config.base_config`.

### Attributes
- `backend`: Integer identifier for the active backend.
- `default_backend`: Fallback identifier.
- `backend_env_key`: Environment variable key for overrides.
- `params`: Dictionary of configuration parameters.

### Methods
- `get_backend_name(backend=None)`: Returns string name for the backend.
- `set_backend(name)`: Sets backend by string name.

## ConfigLoader Class
Found in `config.config_loader`.

### Methods
- `static load(config, explicit_backend=None)`: Loads configuration based on priority (Explicit > Env > Default).
- `static load_from_yaml_file(config, yaml_path)`: Loads from a specific YAML file.

## Example
```python
from config import BaseConfig, ConfigLoader

class MyConfig(BaseConfig):
    def __init__(self):
        super().__init__()
        self.backend_env_key = "DET_BACKEND"
        # ... initialize mappings ...
```
