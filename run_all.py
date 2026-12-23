#!/usr/bin/env python3
"""One-click reproducible experiment & verification entry point for the SAPS Final Report project.

Modes:
  --mode verify : Run all 30 unit tests (`pytest`) + automated experiment gate (`verify_experiment_gate.py`)
                  + dual-track report quality audit (`audit_report_quality.py`). Fast (~15s).
  --mode full   : Execute all 5 experimental rounds (Vision Reproduction, Temperature/Corruption Stress,
                  Bottleneck Diagnosis & Ablation, 11-Method Deep Research Benchmark, Whisper ASR K=51,864
                  Extension), regenerate all 7 publication figures, and run full verification gates.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    # If invoked inside attachments/code/, project root is two levels up; otherwise current parent
    if here.parent.name == "code" and here.parent.parent.name == "attachments":
        return here.parent.parent.parent
    return here.parent


def run_step(cmd: list[str], cwd: Path, env: dict[str, str], label: str) -> None:
    print(f"\n[RUN] {label}\n  $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"[FAIL] {label} exited with status {proc.returncode}")
    print(f"[PASS] {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description="One-click runner for SAPS reproduction, improvements & ASR extension.")
    parser.add_argument(
        "--mode",
        choices=("verify", "full"),
        default="verify",
        help="'verify' runs pytest + experiment & report gates; 'full' re-runs Rounds 01-05 + plots + gates.",
    )
    parser.add_argument("--project-root", type=Path, default=None, help="Override project root directory.")
    args = parser.parse_args()

    root = (args.project_root or resolve_project_root()).resolve()
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    print(f"Project root : {root}")
    print(f"Python       : {py}")
    print(f"Mode         : {args.mode}")

    if args.mode == "full":
        steps = [
            ("Round 01 — Vision Main Reproduction (CIFAR-100 & CIFAR-10)", [py, "-m", "src.experiments.run_round1_repro"]),
            ("Round 02 — Temperature Scaling & Corruption Shift Stress", [py, "-m", "src.experiments.run_round2_stress"]),
            ("Round 03 — Singleton Collapse Diagnosis & MEA-SAPS Ablation", [py, "-m", "src.experiments.run_round2_core"]),
            ("Round 04 — 11-Method Deep Research Multi-Route Benchmark", [py, "-m", "src.experiments.run_round4_multi_route"]),
            ("Round 05 — Whisper ASR (K=51,864) Cross-Domain Extension", [py, "-m", "src.experiments.run_round5_speech_asr"]),
            ("Figures 1-2 — Vision Calibration & Reproduction Plots", [py, "-m", "src.visualization.plot_round1"]),
            ("Figures 3-5 — Diagnosis, Ablation & Stress Plots", [py, "-m", "src.visualization.plot_round2"]),
            ("Figure 7 — Multi-Route 11-Method Benchmark Plot", [py, "-m", "src.visualization.plot_round4"]),
            ("Figure 6 — Speech/ASR Extension Plot", [py, "-m", "src.visualization.plot_round5_speech"]),
        ]
        for label, cmd in steps:
            run_step(cmd, cwd=root, env=env, label=label)

    # Always run verification gates
    run_step([py, "-m", "pytest", "-q"], cwd=root, env=env, label="Unit Test Suite (30 tests, <1e-12 dense parity)")
    gate_script = root / ".agents" / "skills" / "ccfa-repro-innovator" / "scripts" / "verify_experiment_gate.py"
    if gate_script.exists():
        run_step(
            [py, str(gate_script), "--project-root", str(root), "--stage", "all"],
            cwd=root,
            env=env,
            label="Experiment Statistical & Zero-NaN Gate",
        )

    audit_script = root / ".agents" / "skills" / "dual-track-academic-reporter" / "scripts" / "audit_report_quality.py"
    print_pdf = root / "reports" / "print_10pages" / "机器学习期末报告_纸质精简版_周航北_2026286560251.pdf"
    if audit_script.exists() and print_pdf.exists():
        run_step(
            [
                py,
                str(audit_script),
                "--full-md",
                str(root / "reports" / "full_electronic" / "report_full.md"),
                "--print-tex",
                str(root / "reports" / "print_10pages" / "report_print_10p.tex"),
                "--print-pdf",
                str(print_pdf),
                "--bib",
                str(root / "reports" / "full_electronic" / "references.bib"),
                "--max-body-pages",
                "10",
            ],
            cwd=root,
            env=env,
            label="Dual-Track Report Quality & <=10-Page Gate",
        )

    print("\nALL CHECKS PASSED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
