"""Guarda el entorno de ejecución (CPU, RAM, sistema y versiones) para la sección de métodos.

    python 00_environment.py --out results_v2/environment.json
"""
import argparse
import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

PACKAGES = ["numpy", "pandas", "pyarrow", "scikit-learn", "lightgbm", "xgboost", "joblib", "threadpoolctl"]


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor()


def ram_gb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        pass
    try:
        return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 1024 ** 3, 1)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v2/environment.json")
    args = ap.parse_args()
    env = {
        "cpu_model": cpu_model(),
        "cpu_threads": os.cpu_count(),
        "ram_gb": ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PACKAGES},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=1))
    print(json.dumps(env, indent=1))


if __name__ == "__main__":
    main()
