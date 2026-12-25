# Release Notes / Changes

## Unreleased (`feat/unified-detector-factory`)

> Unifies `YOLO-ONNX` and `RF-DETR-ONNX` as git submodules behind `ObjectDetectionBase` (`ObjectDetectionYolo`, `ObjectDetectionRfdetr`), `DetectorFactory`, YAML configuration (`Config`), and `DET_BACKEND=yolo|rfdetr` selection—with zero re-implemented detector code.

### Architecture & Unified Backends

- **refactor:** upgraded C++ library and tests to **C++23** (`cxx_std_23`), restored `cmake/common.cmake` (`include_guard(GLOBAL)` + `find_package(OpenCV REQUIRED)` with zero global options/standards), and adopted `std::expected<T, DetectionError>` (`DetectionUtils`, `PredictionResult`, `PrivateTag` `create()` factories), zero throws, zero mutable out-parameters, and zero anonymous namespaces across C++ code
- **chore:** bumped `libs/Config`, `libs/YOLO-ONNX`, and `libs/RF-DETR-ONNX` submodules to their C++23 refactored commits and cleaned `.clang-tidy` `HeaderFilterRegex`
- **refactor:** added `libs/Config`, `libs/YOLO-ONNX` (`feat/rfdetr-arch-refactor`), and `libs/RF-DETR-ONNX` (`feat/unified-dev-and-new-models`) as git submodules, linked privately into `detection_cpp` to avoid header collisions while sharing single builds of `detection_data::detection_data`, `config_utils::config_utils`, `Logger::logger`, and `onnx_runtime::onnx_runtime`
- **refactor:** replaced `IDetector` / `BaseOnnxDetector` / duplicated `DetectorYolo` & `DetectorRfdetr` implementations with `ObjectDetectionBase` (`object_detection_base.{hpp,cpp}`) and thin adapters `ObjectDetectionYolo` (`object_detection_yolo.{hpp,cpp}`) and `ObjectDetectionRfdetr` (`object_detection_rfdetr.{hpp,cpp}`) delegating directly to `yolo::YOLOModel` and `rfdetr::RFDETRModel`
- **refactor:** removed duplicated `PreprocessContext`, `letterBox`, `scaleBoxFromLetterbox`, `nmsBoxes`, `boxCxcywhToXyxyn`, and `boxCxcywhToXywh` from `DetectionCPP` (now provided solely by the submodules)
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
