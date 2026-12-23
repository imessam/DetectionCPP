#!/usr/bin/env python3
"""
Benchmark Report Generator for DetectionCPP

Reads JSON benchmark results emitted by detection_benchmark and produces a
Markdown report comparing YOLO and RF-DETR backends across devices.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List


def get_system_info() -> Dict[str, str]:
    info: Dict[str, str] = {}
    cpu_model = platform.processor() or "Unknown"
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            if res.returncode == 0:
                cpu_model = res.stdout.strip()
        except Exception:
            pass

    info["cpu_model"] = re.sub(r"\s+", " ", cpu_model)
    info["cpu_cores"] = str(os.cpu_count() or "?")
    info["cpu_threads"] = info["cpu_cores"]

    if sys.platform.startswith("linux"):
        try:
            res = subprocess.run(["nproc", "--all"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                info["cpu_threads"] = res.stdout.strip()
        except Exception:
            pass
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("cpu cores"):
                        info["cpu_cores"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass

    ram_gb = "Unknown"
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = f"{kb / 1024 / 1024:.1f} GB"
                        break
        except OSError:
            pass
    info["ram_gb"] = ram_gb

    gpu = "Not detected"
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if res.returncode == 0 and res.stdout.strip():
                gpus = []
                for line in res.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 3:
                        name, vram_mib, driver = parts
                        gpus.append(f"{name} ({int(vram_mib) / 1024:.1f} GB VRAM, driver {driver})")
                if gpus:
                    gpu = "; ".join(gpus)
        except Exception:
            pass
    info["gpu"] = gpu
    return info


def format_metric(value: float, is_best: bool, is_fps: bool = False) -> str:
    text = f"{value:.2f}"
    if is_best:
        return f"**{text}**" + (" 🚀" if is_fps else "")
    return text


def load_results(results_dir: str) -> List[Dict]:
    items: List[Dict] = []
    path = Path(results_dir)
    if not path.exists():
        print(f"Warning: Results directory '{results_dir}' does not exist", file=sys.stderr)
        return items
    for json_file in sorted(path.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["_file"] = json_file.stem
                items.append(data)
        except Exception as e:
            print(f"Warning: Failed to read {json_file}: {e}", file=sys.stderr)
    return items


def generate_report(results_dir: str = "results", output_file: str = "results.md") -> None:
    results = load_results(results_dir)
    if not results:
        print("No benchmark results found. Cannot generate report.", file=sys.stderr)
        sys.exit(1)

    sys_info = get_system_info()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    yolo_count = sum(1 for r in results if r.get("backend") == "yolo")
    rfdetr_count = sum(1 for r in results if r.get("backend") == "rfdetr")
    cpu_count = sum(1 for r in results if r.get("device", "").lower() == "cpu")
    gpu_count = sum(1 for r in results if r.get("device", "").lower() == "gpu")
    iterations = results[0].get("num_iterations", "N/A")

    lines = [
        "# DetectionCPP Benchmark Results",
        "",
        f"**Generated:** {timestamp}",
        "",
        "## System Information",
        "",
        "| Component | Details |",
        "| :--- | :--- |",
        f"| **CPU** | {sys_info['cpu_model']} |",
        f"| **CPU Cores / Threads** | {sys_info['cpu_cores']} cores / {sys_info['cpu_threads']} threads |",
        f"| **RAM** | {sys_info['ram_gb']} |",
        f"| **GPU** | {sys_info['gpu']} |",
        "",
        "---",
        "",
        "## Summary",
        "",
        f"- **Total benchmarks:** {len(results)}",
        f"- **YOLO backend benchmarks:** {yolo_count}",
        f"- **RF-DETR backend benchmarks:** {rfdetr_count}",
        f"- **CPU benchmarks:** {cpu_count}",
        f"- **GPU benchmarks:** {gpu_count}",
        f"- **Iterations per benchmark:** {iterations}",
        "",
        "## All Models Comparison",
        "",
    ]

    rows = []
    for r in results:
        m = r.get("metrics", {})
        rows.append({
            "backend": r.get("backend", "unknown"),
            "model": r.get("model", r["_file"]),
            "device": r.get("device", "unknown").upper(),
            "provider": r.get("provider", "unknown"),
            "pre": float(m.get("preprocessing", {}).get("median", 0.0)),
            "ort": float(m.get("ort_run", {}).get("median", 0.0)),
            "post": float(m.get("postprocessing", {}).get("median", 0.0)),
            "total": float(m.get("total_processing", {}).get("median", 0.0)),
            "fps": float(m.get("total_processing", {}).get("fps", 0.0)),
        })

    min_pre = min(r["pre"] for r in rows)
    min_ort = min(r["ort"] for r in rows)
    min_post = min(r["post"] for r in rows)
    min_total = min(r["total"] for r in rows)
    max_fps = max(r["fps"] for r in rows)

    lines.append("| Backend | Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| `{row['backend']}` | `{row['model']}` | {row['device']} | `{row['provider']}` "
            f"| {format_metric(row['pre'], row['pre'] == min_pre)} "
            f"| {format_metric(row['ort'], row['ort'] == min_ort)} "
            f"| {format_metric(row['post'], row['post'] == min_post)} "
            f"| {format_metric(row['total'], row['total'] == min_total)} "
            f"| {format_metric(row['fps'], row['fps'] == max_fps, is_fps=True)} |"
        )

    lines.extend(["", "---", ""])
    grouped: Dict[str, List[Dict]] = {}
    for row in rows:
        grouped.setdefault(row["backend"], []).append(row)

    for backend in sorted(grouped):
        b_rows = grouped[backend]
        lines.append(f"## Backend: `{backend}`")
        lines.append("")
        lines.append("| Model | Device | Provider | Preprocess (ms) | ORT Run (ms) | Postprocess (ms) | Total (ms) | FPS |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        bp = min(r["pre"] for r in b_rows)
        bo = min(r["ort"] for r in b_rows)
        bpo = min(r["post"] for r in b_rows)
        bt = min(r["total"] for r in b_rows)
        bf = max(r["fps"] for r in b_rows)
        for row in b_rows:
            lines.append(
                f"| `{row['model']}` | {row['device']} | `{row['provider']}` "
                f"| {format_metric(row['pre'], row['pre'] == bp)} "
                f"| {format_metric(row['ort'], row['ort'] == bo)} "
                f"| {format_metric(row['post'], row['post'] == bpo)} "
                f"| {format_metric(row['total'], row['total'] == bt)} "
                f"| {format_metric(row['fps'], row['fps'] == bf, is_fps=True)} |"
            )
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        "*Note: Best performance values are **highlighted in bold**. "
        "For timing metrics (ms), lower is better. For FPS, higher is better.*"
    )
    lines.append("")

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"✓ Report generated successfully: {output_file}")
    print(f"  - Total results processed: {len(results)}")
    print(f"  - Backends: {len(grouped)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DetectionCPP benchmark report from JSON results")
    parser.add_argument("--results-dir", default="results", help="Directory containing JSON result files")
    parser.add_argument("--output", default="results.md", help="Output markdown file")
    args = parser.parse_args()
    generate_report(args.results_dir, args.output)


if __name__ == "__main__":
    main()
