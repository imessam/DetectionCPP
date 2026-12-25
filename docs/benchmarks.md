# Benchmarks

The `benchmarks/` directory provides an automated C++ benchmark suite (`detection_benchmark`) that discovers ONNX models in `models/onnx/`, infers each model's backend (`yolo` or `rfdetr`), executes them through `DetectorFactory`, and generates `benchmarks/results/results.md`.

---

## How It Works

1. **Discovers models** — scans `models/onnx/` for `.onnx` files and infers backend (`rfdetr` vs `yolo`) from filenames
2. **Builds `detection_benchmark`** — compiles in Release mode with `-DENABLE_BENCHMARKS=ON`
3. **Runs inference** — benchmarks each model over `benchmarks/assets/images/` via `DetectorFactory::create()`
4. **Generates report** — aggregates JSON results into `benchmarks/results/results.md`

---

## Running Benchmarks

```bash
# CPU-only benchmark (5 iterations, no cooldown)
bash benchmarks/run_benchmarks.sh -d cpu -n 5 -c 0 -s 0 -o /path/to/onnxruntime

# Full CPU + GPU benchmark with verbose logging
bash benchmarks/run_benchmarks.sh -n 10 -v
```

### Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `-n <int>` | `10` | Number of iterations per model |
| `-c <float>` | `2` | Cooldown seconds between runs |
| `-s <float>` | `0.1` | Sleep seconds between iterations |
| `-d <mode>` | `all` | Devices to benchmark: `cpu`, `gpu`, or `all` |
| `-r <dir>` | `benchmarks/results` | Custom results directory |
| `-o <path>` | *(auto)* | ONNX Runtime SDK root directory |
| `-v` | Off | Verbose per-iteration timings |

---

## Verified CPU Benchmark Results

Measured on **Intel(R) Xeon(R) CPU @ 2.00GHz** (4 cores / 4 threads, 15.6 GB RAM, CPU-only, ONNX Runtime SDK v1.21.0, 5 iterations over 4 images — full report in `benchmarks/results/results.md`):

| Backend | Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rfdetr` | `rf-detr-nano` | CPU | `CPUExecutionProvider` | **1.34** | 163.57 | 0.09 | 166.03 | 6.02 |
| `rfdetr` | `rf-detr-small` | CPU | `CPUExecutionProvider` | 1.80 | 290.64 | **0.09** | 292.43 | 3.42 |
| `yolo` | `yolo11n` | CPU | `CPUExecutionProvider` | 1.69 | **65.49** | 2.41 | **69.51** | **14.39** |

---

## Generating a Report Standalone

```bash
python3 benchmarks/generate_report.py \
  --results-dir benchmarks/results \
  --output benchmarks/results/results.md
```

---

## Benchmarking Architecture

```mermaid
flowchart TD
    A[run_benchmarks.sh] --> B[Discover models/onnx/*.onnx]
    B --> C[Build detection_benchmark]
    C --> D[Infer backend: yolo / rfdetr]
    D --> E[Run via DetectorFactory]
    E --> F[Save JSON results]
    F --> G[generate_report.py]
    G --> H[results/results.md]
```
