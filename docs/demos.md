# Demos

`DetectionCPP` ships a unified demo binary (`detection_demo`) and helper script (`demos/run_demo.sh`) that showcase switching between `ObjectDetectionYolo` and `ObjectDetectionRfdetr` using `DET_BACKEND`.

| YOLO11n (`DET_BACKEND=yolo`) | RF-DETR Nano (`DET_BACKEND=rfdetr`) |
| :---: | :---: |
| ![YOLO Demo](assets/demo_yolo.jpg) | ![RF-DETR Demo](assets/demo_rfdetr.jpg) |

## Run Both Backends

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
```

Options:

| Option | Default | Description |
| :--- | :--- | :--- |
| `-d <cpu\|gpu>` | `cpu` | Device override passed to `detection_demo` |
| `-i <path>` | `assets/drone_street.jpg` | Input image path |
| `-o <path>` | auto | ONNX Runtime SDK root directory |

## Run `detection_demo` Directly

```bash
# Run both backends sequentially in a single process
./build/examples/detection_demo --both --device cpu --image assets/drone_street.jpg

# Select a single backend via environment variable
DET_BACKEND=yolo ./build/examples/detection_demo --device cpu --output output/demo_yolo.jpg
DET_BACKEND=rfdetr ./build/examples/detection_demo --device cpu --output output/demo_rfdetr.jpg
```
