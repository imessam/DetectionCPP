# Configuration & YAML

`DetectionConfig` extends `BaseConfig` from `libs/Config`, enabling backend selection through either explicit YAML files or the `DET_BACKEND` environment variable.

## Resolution Rules

1. `DetectorFactory::createFromEnv(config_dir)` reads `DET_BACKEND` (case-insensitive: `yolo` or `rfdetr`; defaults to `yolo`).
2. Loads `config_<backend>.yaml` from `config_dir` (defaults to `<SOURCE_ROOT_DETECTION>/configs`).
3. `DetectorFactory::createFromYaml(path)` reads the explicit `backend:` key from the YAML file first, falling back to filename extraction (`config_<backend>.yaml`).
4. `resolveProjectPath()` resolves relative `model_path` and `labels_path` values from the current working directory first, then relative to `SOURCE_ROOT_DETECTION`.

## Supported Keys

| Key | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `backend` | No | `yolo` | Backend name (`yolo`, `rfdetr`, or registered custom backend) |
| `model_path` | **Yes** | `""` | Path to `.onnx` model |
| `labels_path` | No | `""` | Path to newline-delimited class names file |
| `device` | No | `gpu` | Target device (`gpu` or `cpu`) |
| `provider` | No | `auto` | Execution provider filter (`auto`, `tensorrt`, `cuda`, `cpu`) |
| `conf_threshold` | No | `0.25` | Confidence threshold in `[0.0, 1.0]` |
| `iou_threshold` | No | `0.45` | NMS IoU threshold in `[0.0, 1.0]` |
| `max_number_boxes` | No | `50` | Maximum detections returned (`> 0`) |
| `max_detections` | No | `50` | Alias for `max_number_boxes` (used when `max_number_boxes` is left at default) |
| `trt_cache_path` | No | `""` | Directory for TensorRT FP16 engine cache (auto-created) |
| `output_format` | No | `auto` | *(YOLO extra)* `auto`, `nms`, or `end2end` |

## Example YAML Files

=== "`configs/config_yolo.yaml`"

    ```yaml
    backend: yolo
    model_path: models/onnx/yolo11n.onnx
    labels_path: configs/coco.names
    device: gpu
    provider: auto
    conf_threshold: 0.25
    iou_threshold: 0.45
    max_number_boxes: 50
    trt_cache_path: models/trt_engines
    output_format: auto
    ```

=== "`configs/config_rfdetr.yaml`"

    ```yaml
    backend: rfdetr
    model_path: models/onnx/rf-detr-nano.onnx
    labels_path: ""
    device: gpu
    provider: auto
    conf_threshold: 0.5
    iou_threshold: 0.45
    max_number_boxes: 50
    trt_cache_path: models/trt_engines
    ```
