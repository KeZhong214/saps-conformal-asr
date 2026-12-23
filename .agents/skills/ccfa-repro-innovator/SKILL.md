---
name: ccfa-repro-innovator
description: "Project-specific workflow skill for Carbon (High) Lead Architect and Helium (High) Experimental Subagent closed-loop CCF-A paper reproduction, bottleneck diagnosis, algorithmic improvement, and automated statistical gate verification."
---

# CCFA Repro-Innovator Skill

## Purpose & Scope
This project-owned skill governs the iterative **Carbon (High) ↔ Helium (High)** scientific reproduction and algorithmic improvement loop for *Conformal Prediction for Deep Classifier via Label Ranking* (SAPS, ICML 2024) and its proposed extension **MEA-SAPS** (*Margin- and Entropy-Adaptive Sorted Adaptive Prediction Sets*).

## Core Principles
1. **Strict Split Hygiene (Zero Quantile Leakage)**:
   - Every conformal experiment MUST partition evaluation data into three pairwise-disjoint sets: $\mathcal{D}_{\text{tune}}$ (hyperparameter selection and auxiliary statistics such as $\bar{H}_{\text{tune}}$), $\mathcal{D}_{\text{cal}}$ (exact finite-sample order-statistic quantile $\hat{q}_{1-\alpha} = S_{(k^*)}$ with $k^* = \lceil (n_{\text{cal}}+1)(1-\alpha) \rceil$), and $\mathcal{D}_{\text{test}}$ (final untouched evaluation).
2. **Exact Mathematical Nesting & Continuous Tie-Breaking**:
   - Randomized non-conformity scores MUST partition $[0, S_{\max}(x)]$ continuously without jump discontinuities across ranks $o \in \{1, \dots, K\}$.
   - Improved methods MUST include a verified degeneracy check against the original baseline (`MEA-SAPS(beta=0, gamma=0) == SAPS` within $10^{-7}$).
3. **Closed-Loop Carbon ↔ Helium Protocol**:
   - Carbon (High) authors `task_books/round_0k_*.md` using the schema in [task_book_schema.md](references/task_book_schema.md).
   - Helium (`Gemini Helium (High)`) implements code, runs 10-seed experiments, saves raw outputs to `results/raw_runs/` and `results/tables/`, renders dual-encoded (color + marker/linestyle) figures to `results/figures/`, and emits `task_books/feedback_round_0k.json`.
   - Carbon Auditor (`Gemini Carbon (High)`) inspects code, statistical tests (paired Wilcoxon signed-rank test across 10 seeds), and rendered PNG figures; any failure triggers an explicit corrective task book `round_0(k+1)` rather than silent workarounds.
4. **Zero Hallucinated Numbers**:
   - Every table value and figure point MUST originate programmatically from persisted JSON/CSV artifacts verified by [verify_experiment_gate.py](scripts/verify_experiment_gate.py).

## Gate Command
```powershell
python .agents/skills/ccfa-repro-innovator/scripts/verify_experiment_gate.py --project-root "."
```
