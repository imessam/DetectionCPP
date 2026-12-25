# Unified Object Detection Architecture Plan

This plan tracks the staged modernization and unification of three repositories:

| Phase | Repository | Branch | Base | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| Phase 1 | `imessam/RF-DETR-ONNX` | `feat/unified-dev-and-new-models` | `origin/feat/audit-fixes-and-new-rfdetr-models` | Combine `dev` enhancements (`DetectionData`, `Provider`, TRT cache, modern C++ polish) with all PR #11 audit fixes & new RF-DETR model sizes |
| Phase 2 | `imessam/YOLO-ONNX` | `feat/rfdetr-arch-refactor` | `origin/main` | Refactor to match `RF-DETR-ONNX` architecture (C++ & Python), remove committed binary weights/engines, support NMS & NMS-free outputs, validate against fresh Ultralytics `yolo11n.onnx` |
| Phase 3 | `imessam/DetectionCPP` | `feat/unified-detector-factory` | `origin/dev` | Merge both backends into a single C++20 library/CLI with shared `OnnxRuntimeSession`, Template Method `BaseOnnxDetector`, registration-based `DetectorFactory`, YAML configs via `libs/Config` |

---

## Shared Cross-Repository Contracts

### 1. `libs/DetectionData` (Identical across all 3 repos)
- **C++ header-only, OpenCV-free (`cpp/include/detection.h`)**:
  - `detectiondata::BoundingBox` (`x_left`, `y_top`, `width`, `height`)
  - `detectiondata::NormalizedBoundingBox` (`x_left`, `y_top`, `width`, `height`)
  - `detectiondata::Mask` (`width`, `height`, `std::vector<std::uint8_t> data`, `empty()`)
  - `detectiondata::Detection` (`box`, `normalized_box`, `conf`, `class_id`, `track_id`, `is_tracked`, `mask`)
  - `detectiondata::Detections` (`vec_detections`, `fps_detection`)
- **C++ OpenCV bridge (`cpp/include/detection_cv.hpp`)**:
  - `maskToCvMatView(const Mask&)` — zero-copy `CV_8UC1` view
  - `maskFromCvMat(const cv::Mat&)` — contiguous `CV_8UC1` copy
- **Python module (`python/modules/detection.py`)**:
  - `BoundingBox` & `NormalizedBoundingBox` with `to_list()`
  - `Detection` with keyword defaults and optional `mask: Optional[Any] = None`
  - `Detections`

### 2. Unified Logging (`imessam/Logger` + built-in fallback)
- CMake options in every repo's `common.cmake`:
  - `USE_EXTERNAL_LOGGER` (default `ON`): probes `find_package(Logger QUIET)`
  - `FETCH_EXTERNAL_LOGGER` (default `OFF`): fetches `https://github.com/imessam/Logger.git` if not found locally
- Adapter header (`logger.hpp`):
  - When `HAS_EXTERNAL_LOGGER` is defined, includes `<logger.h>` (`imessam/Logger`)
  - Otherwise provides a thread-safe, cross-platform (`localtime_r` / `localtime_s`), zero-dependency header-only implementation of `logger::debug/info/warn/err(sender) << ...`

### 3. Shared Build & Quality Standards
- C++20 across all three repositories (`cxx_std_20`), defaulting to `Release` builds.
- `ENABLE_TESTS` guards GTest (`find_package(GTest QUIET)` with `FetchContent` fallback).
- `ENABLE_CLANG_TIDY` (default `OFF`) — never runs `--fix` during builds.
- Zero committed binary artifacts (`*.onnx`, `*.pt`, `*.pth`, `*.engine`).

### 4. Hardened `OnnxRuntimeSession`
- Shared process-wide `Ort::Env` singleton.
- `Provider` enum (`AUTO`, `TensorRT`, `CUDA`, `CPU`) with `providerFromString` / `providerToString`.
- Strict `"gpu"` / `"cpu"` device validation.
- Configurable TensorRT FP16 engine cache path (auto-created when specified).
- Dynamic-batch & dynamic-shape safe GPU warmup.
- Full-length IEEE-754 FP16 input & output conversion via `cv::convertFp16` (no buffer over-reads, no partial copies).
- Thread-safe `run()` returning owning `CV_32F` `cv::Mat` outputs.

---

## Phase 1: `RF-DETR-ONNX` (`feat/unified-dev-and-new-models`)
- [x] Exclude `*.engine` / `trt_engines/` and nested `models/{onnx,torch}/*` in `.gitignore`
- [x] Add `libs/CMakeLists.txt` and extended `libs/DetectionData` (with `Mask`)
- [x] Update CMake (`common.cmake`, `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `rfdetr_onnxConfig.cmake.in`) with `ONNXRUNTIME_POSSIBLE_PATHS`, optional `imessam/Logger`, opt-in `ENABLE_CLANG_TIDY`, and `GTest` lookup
- [x] Add unified `cpp/include/logger.hpp`
- [x] Merge `Provider` / TRT cache / `std::string_view` / `[[nodiscard]]` with all PR #11 FP16 & multi-model fixes in `onnx_runtime.{hpp,cpp}`, `rfdetr_model.{hpp,cpp}`, `utils.{hpp,cpp}`
- [x] Migrate C++ examples, benchmarks, and tests (`test_utils`, `test_model`, `generate_onnx`) to `detectiondata::Detection` & `Mask`
- [x] Migrate Python runtime, model, `generate_onnx.py`, `test_model.py`, and `pyproject.toml` to `DetectionData` + `provider`/`trt_cache_path`
- [x] Update `README.md`, `docs/cpp_api.md`, `docs/python_api.md`, `docs/quickstart.md`
- [x] Verify: C++ `ctest` (9/9 passed, 1 optional skipped), Python `pytest` (14/14 passed), full `tests/run_tests.sh -d cpu` equivalence pipeline (3/3 passed, Avg IoU `0.9973`)

## Phase 2: `YOLO-ONNX` (`feat/rfdetr-arch-refactor`)
- [x] Mirror `RF-DETR-ONNX` layout cleanly from `main` (never copying `weights/yolov11n.onnx`, `.engine`, or `result.jpg`)
- [x] Copy `assets/coco.names` and `assets/drone_street.jpg`, add `.gitignore` and `.gitkeep` directories
- [x] Add identical `libs/DetectionData` and `libs/CMakeLists.txt`
- [x] Implement C++ library (`yolo_onnx`): `logger.hpp`, `onnx_runtime.{hpp,cpp}`, float-accurate letterbox & class-aware NMS in `utils.{hpp,cpp}`, `YOLOModel` supporting `AUTO`, `NMS` (`[1, 4+C, N]` / `[1, N, 4+C]`), and `END2END` (`[1, N, 6]`)
- [x] Add C++ examples (`image_inference`, `video_inference`), benchmark, and synthetic/real GTest suites
- [x] Implement Python layer (`python/modules/{onnx_runtime,utils,model}.py`, `inference.py`, `benchmarks/benchmark.py`, tests)
- [x] Add `tools/{download_onnx.sh,export_yolo.py,export_fp16.py}`, `tests/` equivalence suite, `.github/workflows/ci.yml`, `README.md`, `AGENTS.md`
- [x] Export fresh Ultralytics `yolo11n.onnx` (gitignored) and verify: C++ `ctest` (10/10 passed), Python `pytest` (7/7 passed), PyTorch vs Python vs C++ equivalence (3/3 passed, Avg IoU `0.9679`), and pure FP16 export + C++ inference (29 detections)

## Phase 3: `DetectionCPP` (`feat/unified-detector-factory`)
- [x] Upgrade `libs/Config` to C++20 (`.find()` instead of `.contains()`, opt-in `ENABLE_CLANG_TIDY`, `ENABLE_TESTS` guard, YAML `backend` key fallback in `loadFromYamlFile`)
- [x] Add identical `libs/DetectionData` and `libs/CMakeLists.txt`
- [x] Add YAML configs (`configs/config_yolo.yaml`, `configs/config_rfdetr.yaml`), `configs/coco.names`, and `assets/drone_street.jpg`
- [x] Implement unified core (`include/detection_cpp/` & `src/`):
  - `logger.hpp`, `types.hpp`, `detection_config.hpp` (+ forwarding `include/detection_config.h`)
  - Single shared `OnnxRuntimeSession`
  - Pure virtual `IDetector` and Template Method `BaseOnnxDetector` (only `preprocess` & `postprocess` differ per subclass)
  - Concrete `DetectorYolo` (`detector_yolo.{hpp,cpp}`) and `DetectorRfdetr` (`detector_rfdetr.{hpp,cpp}`)
  - Registration-based `DetectorFactory` (`create`, `createFromYaml`, `createFromEnv`, `registerBackend`)
  - Shared `utils.{hpp,cpp}` (letterbox, float un-letterbox, NMS, box conversions, drawing with masks/labels/FPS, `saveDetections`)
- [x] Add examples (`image_inference`, `video_inference`), comprehensive GTests (`config_utils_test`, `test_config`, `test_factory`, `test_detectors`, `test_utils`, multi-threaded `predict()`), `.github/workflows/ci.yml`, and `README.md`
- [x] Verify: Release `ctest` (15/15 passed), `-DFETCH_EXTERNAL_LOGGER=ON` build check, real CLI inference via YAML configs for fresh `yolo11n.onnx` (29 detections) and `rf-detr-nanol.sim.onnx` (16 detections)

### YAML Configuration Schema (`DetectionCPP`)
```yaml
backend: yolo                    # "yolo" | "rfdetr" (or custom registered backend)
model_path: models/onnx/yolo11n.onnx  # required
labels_path: configs/coco.names  # optional
device: gpu                      # "gpu" | "cpu"
provider: auto                   # "auto" | "tensorrt" | "cuda" | "cpu"
conf_threshold: 0.25             # [0.0, 1.0]
iou_threshold: 0.45              # [0.0, 1.0]
max_number_boxes: 300            # > 0
trt_cache_path: models/trt_engines
output_format: auto              # extra backend param for YOLO: "auto" | "nms" | "end2end"
```

## Phase 4: Final Audit & Push
- [x] Confirm clean `git status` and zero tracked binary models/engines/build dirs in all 3 repos
- [x] Update checkboxes in `PLAN.md`
- [x] Push `feat/unified-dev-and-new-models`, `feat/rfdetr-arch-refactor`, and `feat/unified-detector-factory` to `origin`
