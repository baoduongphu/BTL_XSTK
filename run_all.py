"""Chạy lần lượt tất cả module xử lý dữ liệu và phân tích hiện có."""

import os
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
MODULES = [
    "src/A0/prepare_A_data.py",
    "src/A0/prepare_B_data.py",
    "src/A1_A2/main.py",
    "src/A3/main.py",
    "src/A4/main.py",
    "src/A5/main.py",
    "src/A6/main.py",
    "src/B/main.py",
]


def main() -> None:
    environment = os.environ.copy()
    environment.setdefault("MPLBACKEND", "Agg")
    environment.setdefault("PYTHONUTF8", "1")
    environment.setdefault("PYTHONIOENCODING", "utf-8")

    for index, module in enumerate(MODULES, start=1):
        print(f"[{index}/{len(MODULES)}] Running {module}...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT_DIR / module)],
            cwd=ROOT_DIR,
            env=environment,
            check=True,
        )

if __name__ == "__main__":
    main()
