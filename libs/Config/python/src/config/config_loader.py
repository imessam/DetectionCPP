import os
import yaml
from typing import Optional, Any
from .base_config import BaseConfig

class ConfigLoader:
    """Utility class to load generic configurations."""
    
    _NO_EXPLICIT_BACKEND = -1

    @staticmethod
    def load_from_yaml_file(config: BaseConfig, yaml_path: str):
        """Loads a configuration from a specified YAML file."""
        try:
            with open(yaml_path, 'r') as f:
                node = yaml.safe_load(f)
                ConfigLoader._from_yaml(config, node)
        except Exception as e:
            print(f"ConfigLoader :: Error loading YAML {yaml_path}: {e}. Using defaults.")

    @staticmethod
    def load(config: BaseConfig, explicit_backend: int = _NO_EXPLICIT_BACKEND):
        """Dynamically loads the current configuration prioritizing the backend."""
        config_dir = config.config_dir
        
        backend_name = ""
        if explicit_backend != ConfigLoader._NO_EXPLICIT_BACKEND:
            backend_name = config.get_backend_name(explicit_backend)
        
        if not backend_name:
            backend_name = ConfigLoader._get_env(config.backend_env_key, config.get_default_backend_name())
            
        target_prefix = f"config_{backend_name}"
        target_ext = ".yaml"
        yaml_path = ""
        
        try:
            if os.path.exists(config_dir):
                for filename in os.listdir(config_dir):
                    if filename.startswith(target_prefix) and filename.endswith(target_ext):
                        yaml_path = os.path.join(config_dir, filename)
                        break
        except Exception as e:
            print(f"ConfigLoader :: Error scanning configs dir: {e}")
            
        if not yaml_path:
            print(f"ConfigLoader :: Could not find config file for backend {backend_name} in {config_dir}. Using defaults.")
            config.set_backend(backend_name)
            return

        print(f"ConfigLoader :: Loading {yaml_path} for backend {backend_name}")
        ConfigLoader.load_from_yaml_file(config, yaml_path)
        config.set_backend(backend_name)

    @staticmethod
    def _from_yaml(config: BaseConfig, node: Any):
        """Parses a YAML node into the configuration object."""
        if not node:
            return

        # Check required keys
        for key in config.required_keys:
            if key in node:
                config.params[key] = str(node[key])
            else:
                raise RuntimeError(f"ConfigLoader :: required key '{key}' is missing")
                
        # Check optional params
        for key in config.params.keys():
            if key in config.required_keys:
                continue
            if key in node:
                config.params[key] = str(node[key])
                
        # Extra params
        for key, value in node.items():
            if key not in config.params and key != "backend":
                config.extra_params[key] = str(value)

    @staticmethod
    def _get_env(key: str, default_val: str = "") -> str:
        """Gets lowercased environment variable value."""
        if not key:
            return default_val
        val = os.environ.get(key)
        if val is None:
            return default_val
        return val.lower()
