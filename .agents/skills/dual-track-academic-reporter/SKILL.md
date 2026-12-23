---
name: dual-track-academic-reporter
description: "Project-specific skill for generating dual-track Chinese machine learning course final reports (Full Electronic Word/PDF/MD + Print Condensed <=10 Body Pages PDF/Word) from verified experimental artifacts with strict academic terminology, zero casual metaphors, de-AI prose auditing, and PyMuPDF visual QA."
---

# Dual-Track Academic Reporter Skill

## Purpose & Scope
Produces two synchronized academic reports from a single verified evidence source (`results/tables/*.csv`, `results/figures/*.pdf|*.png`, `results/raw_runs/*.json`):
1. **Full Electronic Report (`reports/full_electronic/`)**: Word `.docx` (native OMML math via `pypandoc_binary` + `python-docx` formatting), XeLaTeX `.pdf`, and `.md` source.
2. **Print Condensed Report (`reports/print_10pages/`)**: 1 standalone cover page + **strictly ≤ 10 body pages (excluding cover, target 8–9 body pages)** in `.pdf` (XeLaTeX `ctexart`) and `.docx`.

## Mandatory Prose & Style Rules
See [academic_prose_rules.md](references/academic_prose_rules.md):
- **Zero Casual Metaphors**: Strictly forbid colloquial/anthropomorphic analogies; explain mechanisms via mathematical equations, tensor dimensions, probability inequalities, and computational bottlenecks.
- **Standard Academic Terminology**: First appearance of every core English academic term uses `英文原术语（中文释义）`; subsequent appearances may use the English term directly.
- **De-AI Human Academic Style**: Eliminate mechanical AI clichés, defensive throat-clearing, and hollow bullet summaries; build logical paragraph transitions directly from causal and empirical evidence.
- **Zero Hallucinated Numbers**: Every table value and in-text metric MUST match `results/tables/*.csv` exactly.

## Gate Command
```powershell
python .agents/skills/dual-track-academic-reporter/scripts/audit_report_quality.py --full-md reports/full_electronic/report_full.md --print-pdf reports/print_10pages/report_print_10p.pdf --bib reports/full_electronic/references.bib --max-body-pages 10
```
