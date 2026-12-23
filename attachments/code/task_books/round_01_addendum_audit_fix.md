# 实验任务书补充修订单 Round 01.1（Carbon Auditor 审计整改）

- **审计来源**：`carbon_scientific_auditor` (`Gemini Carbon (High)`) 对 Round 01 的审计结论 `REVISE`
- **指定执行子代理**：`helium_experimenter` (`Gemini Helium (High)`)

## 阻塞性修复项 [B1]：`ESCV` 口径与论文严格对齐（排除 $j=0$ 空集层）

1. **`src/evaluation/metrics.py`**：
   - 在 `escv(...)` 中增加参数 `exclude_empty: bool = True`；当 `exclude_empty=True` 时跳过 `sz == 0`，使 `escv` 与 `escv_weighted` 严格按 Huang et al. (ICML 2024, Section 4.1) 在非空预测集规模 $j \in \{1, \dots, K\}$ 上计算，消除 $|\mathcal{J}_0| \ge 30$ 时覆盖违背度人为阶跃饱和至 $1-\alpha$（如 CIFAR-10 全部 48 格饱和为 `0.9000`）的统计失真。
   - **保持 `build_prediction_sets` 的 `allow_zero_sets=True` 完全不变**，同时在 `evaluate_prediction_sets(...)` 中保留独立指标 `empty_rate`（并可额外记录 `escv_including_empty` 备查，主口径 `escv` / `escv_weighted` / `escv_num_strata` 均采用 `exclude_empty=True`）。
2. **`tests/test_conformal.py`**：
   - 新增单元测试 `test_escv_excludes_empty_stratum_by_default`，验证当样本中存在 $\ge 30$ 个空集（$|C(x)|=0$）时，`empty_set_rate` 如实反映空集比例，而 `escv(..., exclude_empty=True)` 不被空集层强制拉升至 $1-\alpha$。
3. **`src/visualization/plot_round1.py`**：
   - Fig 1(a)：将 `ylim` 从 `(0.0, 1.02)` 调整为 `(-0.03, 1.03)`，避免 `VGG-16-BN` 在 `Accuracy = 0.0` 处的方形标记点被底轴裁切。
   - Fig 2(b)：更新为非空口径 `ESCV` 后，将 `ylim` 设为动态自适应 `max(escv_mean + escv_std) * 1.28`（至少 `0.35`），确保柱顶数值与图例零碰撞、柱高清晰舒展。
4. **CPU 快速重跑与验证（无需重新提取 GPU logits）**：
   - 重新运行 `pytest tests/test_conformal.py -v`、`src/experiments/run_round1_repro.py`、`src/visualization/plot_round1.py` 以及 `verify_experiment_gate.py --stage round1`；
   - 更新 `task_books/feedback_round_01.json`（新增 `"audit_revision": "round_01.1"` 字段记录整改前后变化），并重新读取检查 `fig1_miscalibration_motivation.png` 与 `fig2_repro_saps_main.png`。
