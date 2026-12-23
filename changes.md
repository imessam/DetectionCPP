# Release Notes / Changes

## Unreleased (`feat/unified-detector-factory`)

> Unifies `YOLO-ONNX` and `RF-DETR-ONNX` into a single C++20 library behind `OnnxRuntimeSession`, `BaseOnnxDetector`, `DetectorFactory`, YAML configuration (`libs/Config`), and `DET_BACKEND=yolo|rfdetr` selection.

### Architecture & Unified Backends

- **refactor:** migrated `libs/DetectionData`, `libs/Config`, `Logger` adapter, and `OnnxRuntimeSession` onto the shared `imessam/ComputerVision-core` git submodule (`libs/ComputerVision-core`), refactored CMake to match `Template_cpp_python` (only `ENABLE_TESTS` option, per-target `cxx_std_20`, root `.clang-tidy`), and updated GitHub Actions CI with recursive submodule checkout, `clang-tidy`, and strict MkDocs build
- **feat:** introduce `IDetector` abstract interface and Template Method `BaseOnnxDetector` owning shared ONNX Runtime lifecycle, timings, class names, and thread-safe per-call `PreprocessContext`
- **feat:** implement `DetectorYolo` (`include/detection_cpp/detector_yolo.hpp`, `src/detector_yolo.cpp`) supporting standard NMS (`[1, 4+C, N]` / `[1, N, 4+C]`) and end-to-end NMS-free (`[1, N, 6]`) YOLO outputs with float-accurate un-letterboxing
- **feat:** implement `DetectorRfdetr` (`include/detection_cpp/detector_rfdetr.hpp`, `src/detector_rfdetr.cpp`) supporting ImageNet normalization, 200/300-query detection heads, and optional instance segmentation `Mask` outputs
- **feat:** add registration-based `DetectorFactory` (`create`, `createFromYaml`, `createFromEnv`, `registerBackend`, `registeredBackends`) with static-init-safe built-in registration for `"yolo"` and `"rfdetr"`
- **feat:** share a hardened `OnnxRuntimeSession` with process-wide `Ort::Env`, `Provider` enum (`AUTO`, `TensorRT`, `CUDA`, `CPU`), TensorRT FP16 engine caching (`trt_cache_path`), dynamic-shape safe warmup, and full IEEE-754 FP16 conversion via `cv::convertFp16`

### Configuration & Shared Libraries

- **feat:** add `DetectionConfig` backed by `libs/Config` with `DET_BACKEND=yolo|rfdetr` environment selection, YAML schemas (`configs/config_yolo.yaml`, `configs/config_rfdetr.yaml`), and `max_number_boxes` (alias `max_detections`) defaulting to `50`
- **refactor:** resolve all `clang-tidy` warnings using `private: static constexpr` member constants, `std::span`, `std::array`, and private member helpers (zero warnings with `-DENABLE_CLANG_TIDY=ON`)
- **feat:** add `resolveProjectPath()` in `base_onnx_detector.cpp` so relative `model_path` / `labels_path` entries work from both repository root and `build/`
- **fix:** update `libs/Config/cpp/src/config_loader.cpp` for strict C++20 compatibility (replacing C++23 `std::string::contains()`) and prefer explicit YAML `backend:` keys before filename extraction
- **feat:** adopt shared OpenCV-free `libs/DetectionData` (`Detection` + optional `Mask` + `detection_cv.hpp` bridge) matching `RF-DETR-ONNX` and `YOLO-ONNX` byte-for-byte
- **feat:** add unified `include/detection_cpp/logger.hpp` adapter supporting external `imessam/Logger` (`find_package(Logger QUIET)` or `-DFETCH_EXTERNAL_LOGGER=ON`) with automatic thread-safe header-only fallback

### Fixes & Refactoring

- **refactor:** rename detector headers/sources/classes to `detector_yolo.{hpp,cpp}` (`DetectorYolo`) and `detector_rfdetr.{hpp,cpp}` (`DetectorRfdetr`)
- **fix:** resolve dangling temporary `Ort::TypeInfo` reference when caching output metadata in `src/onnx_runtime.cpp`
- **fix:** fix `CMakeLists.txt` export list (`config_utils` + `detection_cpp`), `CMAKE_INCLUDE_CURRENT_DIR` leakage, and `include(CTest)` ordering so all unit tests are discovered by `ctest`

### Demos, Benchmarks, Tests & Docs

- **feat:** add `detection_demo` (`examples/demo.cpp`) and `demos/run_demo.sh` exercising `DET_BACKEND=yolo` and `DET_BACKEND=rfdetr` through `DetectorFactory`
- **feat:** add C++ benchmarking suite (`benchmarks/benchmark.cpp`, `benchmarks/generate_report.py`, `benchmarks/run_benchmarks.sh`) gated by `-DENABLE_BENCHMARKS=ON`
- **test:** add 17 GTest cases (`test_config`, `test_utils`, `test_factory`, `test_detectors`) including `FactoryTest.EnvBackendCaseInsensitive` and `DetectorsTest.RealModelsViaEnvBackend`
- **docs:** add MkDocs Material site (`mkdocs.yml`, `docs/`, `.github/workflows/deploy-docs.yml`), `changes.md`, and updated `README.md` with verified CPU benchmark numbers
