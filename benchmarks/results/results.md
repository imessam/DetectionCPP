# DetectionCPP Benchmark Results

**Generated:** 2026-12-23 08:36:20

## System Information

| Component | Details |
| :--- | :--- |
| **CPU** | Intel(R) Xeon(R) CPU @ 2.00GHz |
| **CPU Cores / Threads** | 4 cores / 4 threads |
| **RAM** | 15.6 GB |
| **GPU** | Not detected |

---

## Summary

- **Total benchmarks:** 3
- **YOLO backend benchmarks:** 1
- **RF-DETR backend benchmarks:** 2
- **CPU benchmarks:** 3
- **GPU benchmarks:** 0
- **Iterations per benchmark:** 5

## All Models Comparison

| Backend | Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rfdetr` | `rf-detr-nano` | CPU | `CPUExecutionProvider` | **1.34** | 163.57 | 0.09 | 166.03 | 6.02 |
| `rfdetr` | `rf-detr-small` | CPU | `CPUExecutionProvider` | 1.80 | 290.64 | **0.09** | 292.43 | 3.42 |
| `yolo` | `yolo11n` | CPU | `CPUExecutionProvider` | 1.69 | **65.49** | 2.41 | **69.51** | **14.39** 🚀 |

---

## Backend: `rfdetr`

| Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rf-detr-nano` | CPU | `CPUExecutionProvider` | **1.34** | **163.57** | 0.09 | **166.03** | **6.02** 🚀 |
| `rf-detr-small` | CPU | `CPUExecutionProvider` | 1.80 | 290.64 | **0.09** | 292.43 | 3.42 |

## Backend: `yolo`

| Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `yolo11n` | CPU | `CPUExecutionProvider` | **1.69** | **65.49** | **2.41** | **69.51** | **14.39** 🚀 |

---

*Note: Best performance values are **highlighted in bold**. For timing metrics (ms), lower is better. For FPS, higher is better.*
