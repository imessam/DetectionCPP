# Config Library Overview

The Config library provides a robust mechanism for managing module configurations in multi-backend systems. It allows developers to define a set of required and optional parameters, which can be loaded from YAML files or overridden by environment variables.

## Core Concepts

### BaseConfig
The `BaseConfig` class (available in both C++ and Python) is the foundation for all configuration objects. It stores:
- **Backend Mapping**: Enums and strings to identify different backends (e.g., `yolo`, `tensorrt`).
- **Required Keys**: Parameters that MUST be present in the configuration.
- **Parameters**: A dictionary/map of optional parameters with default values.
- **Extra Parameters**: Any additional keys found in the YAML file that weren't explicitly defined.

### ConfigLoader
The `ConfigLoader` is a utility that:
1.  Determines the active backend (Explicit > Environment > Default).
2.  Automatically lowercases the backend name from environment variables.
3.  Searches for a matching YAML file (e.g., `config_yolo.yaml`).
4.  Parses the YAML and populates the `BaseConfig` object.

## Getting Started

Check the [C++ API](cpp-api.md) or [Python API](python-api.md) for language-specific integration details.
