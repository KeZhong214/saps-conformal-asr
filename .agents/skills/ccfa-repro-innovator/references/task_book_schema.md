# Carbon ↔ Helium Task Book & Feedback Schema

## 1. Task Book (`task_books/round_0k_<slug>.md`)
Each Task Book issued by Carbon (High) MUST contain:
1. **Objective & Scope**: Exact hypotheses or baseline claims to verify.
2. **Mathematical Specification**: Formal equations, tie-breaking rules, exact quantile index $k^* = \lceil(n_{\text{cal}}+1)(1-\alpha)\rceil$, and symbol-to-variable mapping.
3. **Split & Seed Protocol**: Disjoint split sizes $(|\mathcal{D}_{\text{tune}}|, |\mathcal{D}_{\text{cal}}|, |\mathcal{D}_{\text{test}}|)$, seed list, and strict anti-leakage constraints.
4. **Required Deliverables**: Exact paths for `src/`, `tests/`, `results/raw_runs/`, `results/tables/`, and `results/figures/`.
5. **Acceptance Gates**: Quantitative pass/fail thresholds audited by `carbon_scientific_auditor`.

## 2. Structured Feedback (`task_books/feedback_round_0k.json`)
Helium MUST emit UTF-8 JSON with the following top-level keys:
```json
{
  "round": 1,
  "task_book": "task_books/round_01_reproduction.md",
  "executor_model": "Gemini Helium (High)",
  "status": "completed",
  "environment": {"python": "...", "torch": "...", "device": "..."},
  "artifacts_produced": ["results/tables/...", "results/figures/..."],
  "key_metrics": {},
  "unit_test_summary": {"passed": 0, "failed": 0},
  "anomalies_or_notes": []
}
```
