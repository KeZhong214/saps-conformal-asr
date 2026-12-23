# 实验任务书 Round 01：ICML 2024《SAPS》核心算法复现与校准失真动机验证

- **签发主控模型**：Gemini Carbon (High)
- **指定执行子代理**：`helium_experimenter` (`Gemini Helium (High)`)
- **项目根目录**：`.`
- **Python 解释器**：`./.venv/Scripts/python.exe`
- **目标论文**：Jianguo Huang et al., *Conformal Prediction for Deep Classifier via Label Ranking* (ICML 2024, `arXiv:2310.06430`)

---

## 一、核心数学定义与实现规范（严禁近似偏离）

给定深度分类器输出的预测概率分布 $\hat{\pi}(x) \in \Delta^{K-1}$，按概率从大到小排序（概率完全相等时按类别索引升序稳定打破平局）得到 $\hat{\pi}_{(1)}(x) \ge \hat{\pi}_{(2)}(x) \ge \dots \ge \hat{\pi}_{(K)}(x)$，记标签 $y$ 的 1-based 排序位置为 $o(y, \hat{\pi}(x)) \in \{1, \dots, K\}$。对每个样本独立采样随机化变量 $u \sim \mathcal{U}[0, 1]$（由 `(seed, split_name, sample_idx)` 确定性控制随机数种子）。

须在 `src/conformal/scores.py` 与 `src/conformal/predictor.py` 中逐公式实现以下 4 种非一致性得分与对应预测集构造算法：

1. **LAC / THR（Least Ambiguous Set-Valued Classifiers, Sadinle et al. 2019）**：
   $$S_{\text{LAC}}(x, y) = 1 - \hat{\pi}_y(x)$$
   预测集 $\mathcal{C}_{\text{LAC}}(x) = \{y \in \mathcal{Y} : 1 - \hat{\pi}_y(x) \le \hat{q}_{1-\alpha}\}$。严格记录真实空集率 `empty_rate`（不强行掩盖空集，保持与论文标准口径一致）。

2. **APS（Adaptive Prediction Sets, Romano et al. NeurIPS 2020）**：
   $$S_{\text{APS}}(x, y, u) = \sum_{j=1}^{o(y,\hat{\pi}(x))-1} \hat{\pi}_{(j)}(x) + u \cdot \hat{\pi}_{(o(y,\hat{\pi}(x)))}(x)$$

3. **RAPS（Regularized Adaptive Prediction Sets, Angelopoulos et al. ICLR 2021）**：
   采用连续无跳变随机化形式（避免阶跃不连续导致过度覆盖）：
   $$S_{\text{RAPS}}(x, y, u) = \sum_{j=1}^{o-1} \bigl[\hat{\pi}_{(j)}(x) + \lambda_{\text{raps}}\mathbb{I}(j > k_{\text{reg}})\bigr] + u \cdot \bigl[\hat{\pi}_{(o)}(x) + \lambda_{\text{raps}}\mathbb{I}(o > k_{\text{reg}})\bigr]$$
   超参数网格：$k_{\text{reg}} \in \{1, 2, 5, 10\}$，$\lambda_{\text{raps}} \in \{0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20\}$。

4. **SAPS（Sorted Adaptive Prediction Sets, Huang et al. ICML 2024）**：
   $$S_{\text{SAPS}}(x, y, u) = \begin{cases} u \cdot \hat{\pi}_{(1)}(x), & o(y, \hat{\pi}(x)) = 1, \\ \hat{\pi}_{(1)}(x) + \bigl(o(y, \hat{\pi}(x)) - 2 + u\bigr) \cdot \lambda, & o(y, \hat{\pi}(x)) \ge 2. \end{cases}$$
   超参数网格：$\lambda \in \{0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50\}$。

5. **有限样本精确分位数标定（严禁插值误差）**：
   对校准集 $\mathcal{D}_{\text{cal}}$（样本数 $n_{\text{cal}}$）的非一致性得分升序排列得 $S_{(1)} \le \dots \le S_{(n_{\text{cal}})}$，计算精确阶数：
   $$k^* = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$$
   若 $k^* \le n_{\text{cal}}$，则 $\hat{q}_{1-\alpha} = S_{(k^*)}$（即 0-based `np.sort(scores)[k_star - 1]`）；若 $k^* > n_{\text{cal}}$，则 $\hat{q}_{1-\alpha} = +\infty$。

---

## 二、数据集、骨干模型与零泄漏切分协议

1. **视觉基准与 4 种异构深度骨干网络**：
   - 数据集：**CIFAR-100** ($K=100$, 10,000 测试图) 与 **CIFAR-10** ($K=10$, 10,000 测试图)，下载并缓存至 `data/torchvision_cache/`。
   - 骨干模型：通过 `torch.hub.load("chenyaofo/pytorch-cifar-models", hub_name, pretrained=True)` 加载 4 种结构各异的预训练深度模型（`ResNet-56`、`VGG-16-BN`、`RepVGG-A2`、`MobileNetV2`），在本地 RTX 5070 GPU 上提取全量测试集 logits 并连同真值标签与统计量缓存至 `data/cached_logits/<dataset>_<model>.npz`。
   - **容错回退**：仅当某个 `torch.hub` 权重无法拉取时，在 RTX 5070 上本地混合精度训练 CIFAR 适配 `ResNet-18`/`DenseNet-121` 替代，严禁伪造随机 logits。

2. **三集合严格互斥切分（Zero Quantile Leakage）**：
   对 10 个随机种子 `seeds = [42..51]`，将 10,000 个测试样本随机置换并划分为三个两两完全不相交的子集：
   - $\mathcal{D}_{\text{tune}}$：1,000 样本（仅用于 RAPS/SAPS 超参数网格搜索：在 $\mathcal{D}_{\text{tune}}$ 内部执行 5 次随机 50/50 校准-验证划分，选取最小化平均预测集规模 `APSS` 的超参数）；
   - $\mathcal{D}_{\text{cal}}$：4,000 样本（绝对不参与超参挑选，仅用于计算最终共形阈值 $\hat{q}_{1-\alpha}$）；
   - $\mathcal{D}_{\text{test}}$：5,000 样本（绝对不参与调参与标定，仅用于最终指标评估）。
   须将所有种子的切分互斥性校验结果写入 `results/raw_runs/split_integrity_check.json`（含 `"all_splits_pairwise_disjoint": true`）。

3. **评价指标（`src/evaluation/metrics.py`）**：
   - `Marginal Coverage`：$\frac{1}{|\mathcal{D}_{\text{test}}|}\sum_{i}\mathbb{I}(y_i \in \mathcal{C}(x_i))$
   - `APSS`（平均预测集规模）：$\frac{1}{|\mathcal{D}_{\text{test}}|}\sum_{i}|\mathcal{C}(x_i)|$
   - `ESCV`（逐规模覆盖率违背度，Huang et al. ICML 2024）：对满足 $|\mathcal{J}_j| \ge 30$ 的集合规模分层 $\mathcal{J}_j = \{i : |\mathcal{C}(x_i)| = j\}$，计算 $\max_j \max(0, 1 - \alpha - \text{Cov}(\mathcal{J}_j))$
   - `SSCV`（按规模桶分层覆盖率违背度，Angelopoulos et al. ICLR 2021）：按桶 `[0-1], [2-3], [4-6], [7-10], [11-20], [21-100]`（筛选桶内样本数 $\ge 30$）计算最大覆盖率欠缺
   - `WCCG`（最差类别/难度分位覆盖率缺口）：按类别或 Top-1 置信度 10 分位统计最差组欠覆盖缺口
   - `ECE`（15-bin Expected Calibration Error）与 `NLL`（负对数似然）。

---

## 三、交付产物与单元测试验收标准

1. **模块化源码**：`src/data/vision_loader.py`、`src/conformal/scores.py`、`src/conformal/predictor.py`、`src/evaluation/metrics.py`、`src/experiments/run_round1_repro.py`、`src/visualization/plot_round1.py`。
2. **单元测试（`tests/test_conformal.py`）**：验证 (a) 精确阶数分位数下界与理论值一致；(b) `APS` / `RAPS` / `SAPS` 跨排序位置区间连续无跳变；(c) 相同样本不同随机切分下三集合零交集；(d) 确定性随机种子下完全可复现；(e) `ESCV` / `SSCV` / `ECE` 边界用例。
3. **CSV 汇总表**：
   - `results/tables/backbone_calibration_stats.csv`
   - `results/tables/repro_cifar_main_summary.csv`（主对比：CIFAR-100 与 CIFAR-10 × 4 模型 × $\alpha \in \{0.05, 0.10\}$ × 4 方法，含 10 种子 `mean` 与 `std`）
   - `results/tables/repro_cifar_alpha_sweep.csv`（$\alpha \in \{0.05, 0.10, 0.15, 0.20\}$ 敏感性扫描）
   - 逐种子原始明细保存于 `results/raw_runs/round1_per_seed.csv`。
4. **出版级双编码图表（300 DPI PNG + 矢量 PDF，色彩 + 线型/标记点兼容黑白打印）**：
   - `results/figures/fig1_miscalibration_motivation.(png|pdf)`：骨干模型校准可靠性图（Reliability Diagram + ECE）与 Top-$k$ 排序累积准确率对比（复现原文核心动机）。
   - `results/figures/fig2_repro_saps_main.(png|pdf)`：CIFAR-100 四模型 `APSS` 与 `ESCV` 柱状对比 + $\alpha$ 扫描折线图。
5. **结构化反馈文件**：`task_books/feedback_round_01.json`（严格符合 `task_book_schema.md`）。

### 验收门槛（Carbon Auditor 审计项）
- `pytest tests/test_conformal.py -v` 全部通过（0 failed）；
- 所有 10 种子覆盖率均值均位于 $[1-\alpha - 0.012, 1-\alpha + 0.015]$ 有限样本合法区间内；
- 在 CIFAR-100 失校准深度模型上，成功复现 `SAPS` 相比 `APS` 显著降低 `APSS` 与 `ESCV` 的核心论文结论。
