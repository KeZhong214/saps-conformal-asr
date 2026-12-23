# 实验任务书 Round 03：Carbon Auditor 审计精修（嵌套网格对齐、内层分层阈值自适应与精确单点集坍塌诊断）

- **签发主控模型**：Gemini Carbon (High)（依据 `carbon_scientific_auditor` 对 Round 02 的逐行日志与图表审计结论 `REVISE`）
- **指定执行子代理**：`helium_experimenter` (`Gemini Helium (High)`)
- **项目根目录**：`.`

---

## 一、阻塞性整改项（全部基于缓存 logits 与表格数据在 CPU 重跑，无需重新提取 GPU 特征）

### [B1] 严格嵌套超参网格对齐（消除 CIFAR-10 网格非对称混淆与 CIFAR-100 上界截断）
- `configs/experiment_config.yaml` 中已将 `mea_saps.lam` 对齐为与 `saps.lam` **完全一致**的 12 点网格：
  `[0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]`
- 确保视觉主实验、消融实验、温度/失真压力测试以及多分类表格实验均统一读取该嵌套网格，保证 $\text{SAPS} \subset \text{MEA-SAPS}$ 在所有数据集上严格成立。

### [B2] 内层验证集 `iv_idx` 分层阈值按样本量比例缩放（修复 $J_\eta$ 在小验证集盲区）
- **外部测试评估保持 100% 不变**：`src/evaluation/metrics.py` 中 $\mathcal{D}_{\text{test}}$ 的 `min_stratum_size = 30` 严禁修改。
- **内层调参自适应缩放**：在 `src/conformal/predictor.py` 的 `tune_mea_saps_inner` 中，按内层验证半集规模 `n_half = len(iv_idx)` 自适应计算内层分层支持阈值：
  ```python
  inner_min_stratum = max(10, int(round(min_stratum_size * (n_half / 5000.0))))
  ```
- 在 `_fast_escv_nonempty` 中，若满足 `count >= inner_min_stratum` 的非空精确规模层（$j \ge 1$）不足 2 层，但多标签集合尾部 $\{x \in \text{iv\_idx} : |C(x)| \ge 2\}$ 的样本量 $\ge \text{inner\_min\_stratum}$，则将合并多标签尾部的覆盖偏差 $\max(0, (1-\alpha) - \widehat{\text{Cov}}(|C|\ge 2))$ 纳入内层 `val_escv`，使 $J_\eta$ 在 CIFAR-10 与表格数据集上具备真实的条件覆盖判别力。
- 在 `tests/test_conformal.py` 中新增单元测试验证该内层分层逻辑且严格不触碰 $\mathcal{D}_{\text{cal}} \cup \mathcal{D}_{\text{test}}$。

### [B3] 修正 `MEA-SAPS` 单点集坍塌精确数学阈值与 Fig 3 跨四骨干诚实可视化
- 在 `src/experiments/run_round2_core.py` 中：
  - 针对 `SAPS`，精确坍塌阈值为 $1 + \lambda$（$\phi_{\max} = 1.0$）；
  - 针对 `MEA-SAPS`，精确坍塌阈值为 $1 + \lambda \phi_\gamma^{\max}$，其中 $\phi_\gamma^{\max} = \exp\bigl(\gamma \cdot \operatorname{clip}(\frac{\bar{H}_{\text{tune}}}{\sigma_{H,\text{tune}} + 10^{-6}}, -3, 3)\bigr)$；
  - 将诊断字段更新为 `q_gt_collapse_thresh = float(q_hat > 1.0 + lam_v * phi_max)`，并在代码/单测中断言 `q_gt_collapse_thresh == 1.0` 必然蕴含 `singleton_rate == 0.0`（零数学矛盾）。
- 将 `results/tables/saps_bottleneck_diagnosis.csv` 扩展覆盖 **全部 4 个 CIFAR-100 骨干网络**（`ResNet-56`, `VGG-16-BN`, `RepVGG-A2`, `MobileNetV2`，$\alpha=0.10$）。
- 重构 `src/visualization/plot_round2.py` 中的 `plot_fig3_diagnosis`（3 个清晰面板覆盖全部 4 骨干）：
  - **Panel (a)**：4 骨干的最差置信度分层覆盖缺口 `WCCG_conf ↓`（及高熵 Q5 欠覆盖缺口）对比（`SAPS` vs `MEA(η=0)` vs `MEA(η=0.5)`）；
  - **Panel (b)**：4 骨干在困难子集（双峰模糊子集 & 高熵 Q5 子集）上的预测集规模压缩 `APSS ↓` 对比（`APS` vs `SAPS` vs `MEA(η=0.5)`）；
  - **Panel (c)**：全部 4 骨干上的高置信度被迫多标签率（$\hat{\pi}_{(1)} > 0.99 \implies |\mathcal{C}(x)| \ge 2$，`↓`），如实展示中等置信度骨干（`RepVGG-A2`, `MobileNetV2`）上的显著改善以及极端尖峰模型（`VGG-16-BN`）上因 $\bar{H}_{\text{tune}} \approx 0.05$ 带来的理论边界。

---

## 二、非阻塞图表细节打磨（同步完成）
1. **Fig 4 Panel (c)（APSS–ESCV 帕累托前沿）**：将主坐标轴聚焦于高竞争核心区 `APSS ∈ [2.20, 3.25]`（或加入清晰放大子图 `inset_axes`），并用带箭头文本标注右侧离群基准 `APS (APSS=6.18, ESCV=0.093)`，彻底消除 `SAPS / MEA-SAPS` 簇被挤压在左侧 18% 区间的问题。
2. **Fig 6 Panel (b)（多分类表格跨范式对比）**：将 `ylim` 上界由 `1.32` 放宽至 `1.42`，确保 `Satimage APS` 误差棒顶端与顶部图例留有充足空白。

---

## 三、重跑、门控与反馈输出
1. 运行 `pytest tests/test_conformal.py -v`（全部通过）；
2. 重跑 `run_round2_core.py`、`run_round2_stress.py`、`run_round2_tabular.py` 与 `plot_round2.py`（全部使用已缓存 logits 与表格数据）；
3. 运行 `verify_experiment_gate.py --project-root "." --stage all` 确认 `PASS`（0 errors）；
4. 逐张 `read_file` 巡检更新后的 `fig3`, `fig4`, `fig5`, `fig6`，写入 `task_books/feedback_round_03.json` 并同步刷新 `task_books/feedback_round_02.json` 中的最新指标摘要。
