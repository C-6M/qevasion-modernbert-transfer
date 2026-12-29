"""
One-command end-to-end reproducibility runner for the entire project:
  adapter -> eda -> tfidf -> bge -> modernbert -> transfer -> analysis -> reports & PPT.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    py = sys.executable
    steps = [
        [py, "-m", "src.adapter"],
        [py, "-m", "src.eda"],
        [py, "-m", "src.train_tfidf"],
        [py, "-m", "src.train_bge"],
        [py, "-u", "-m", "src.train_modernbert", "--variants", "short256", "long1536", "hier_mtl"],
        [py, "-u", "-m", "src.train_transfer"],
        [py, "-u", "-m", "src.analyze_and_plot"],
        [py, "src/plot_architectures.py"],
        [py, "src/plot_formulas.py"],
        [py, "src/build_lab_report.py"],
        [py, "src/build_term_paper.py"],
        [py, "src/build_ppt.py"],
        [py, "gan_cubic/train_gan_cubic.py"],
        [py, "gan_cubic/build_quiz5_docx.py"],
        [py, "src/verify_deliverables.py"],
    ]
    for cmd in steps:
        run_step(cmd)
    print("\n=== ALL PIPELINE STEPS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
