# v3.1 Release Notes

> Changes since v3.0

## Build System

- **chore:** upgrade CMake version, define project metadata, and enforce C++14 standard across build files
- **fix:** use absolute path for `config_loader.cpp` in `CMakeLists.txt` to ensure correct source resolution
- **chore:** comment out `warning-as-errors` compiler configuration in CMake files

## Refactoring

- **refactor:** upgrade to C++20, modernize config loader, and improve build configuration
- **refactor:** modernize function signatures using trailing return types and rename backend member to `current_backend`
