# 实验任务书 Round 04：深度文献调研多路线改进算法横向对比基准实验

- **签发主控模型**：Gemini Carbon (High)
- **文献调研依据**：[deep_research_post_saps_2024_2026.md](docs/deep_research_post_saps_2024_2026.md)
- **指定执行子代理**：`helium_experimenter` (`Gemini Helium (High)`)
- **项目根目录**：`.`

---

## 一、实验目标与防泄漏硬约束

在已缓存的 CIFAR-100 与 CIFAR-10 四骨干网络 logits 上（10 随机种子 `42..51`，严格互斥三集切分 `1000 / 4000 / 5000`，$\alpha \in \{0.05, 0.10\}$），系统实现并横向评估 **自研残差反坍塌改进（Step A）** 与 **2024–2026 顶会深度调研三条前沿改进路线及融合方案（Step B）**。

**严格零泄漏铁律**：
- 所有辅助统计量（$R_{\text{ref}}$、$\bar{H}_{\text{tune}}$、$\sigma_{H,\text{tune}}$、最优温度 $t^*$、类别难度簇映射 $m(y)$）及全部超参数，必须**严格仅在 $\mathcal{D}_{\text{tune}}$（内层 5 折交叉验证时仅在 `ic_idx`）上拟合与冻结**，严禁任何信息跨越至 $\mathcal{D}_{\text{cal}}$ 或 $\mathcal{D}_{\text{test}}$。
- 外部测试集评价指标保持与 Round 01–03 100% 一致（非空分层 `ESCV` `min_stratum_size=30`）。

---

## 二、待实现的五类改进算法数学规格（`src/conformal/`）

### 1. Step A：自研反坍塌改进 `RC-SAPS` 与 `RC-MEA-SAPS`
记残差概率质量 $R_1(x) = 1 - \hat{\pi}_{(1)}(x) \in [0, 1]$，在调参校准半集上估计 $R_{\text{ref}} = \max\bigl(10^{-3}, \operatorname{median}_{x} R_1(x)\bigr)$，定义有界残差置信门控：
$$\psi_\kappa(x) = \operatorname{clip}\!\left(\left(\frac{R_{\text{ref}} + \tau}{R_1(x) + \tau}\right)^\kappa,\; 0.25,\; 8.0\right), \qquad \tau = 0.005,\; \kappa \in \{0.0, 0.30, 0.50, 0.75, 1.00\}$$
得分函数定义：
$$S_{\text{RC-MEA-SAPS}}(x, y, u) = \begin{cases} u \cdot \hat{\pi}_{(1)}(x), & o = 1, \\[4pt] \hat{\pi}_{(1)}(x) + \lambda \cdot \psi_\kappa(x) \cdot \phi_\gamma(x) \cdot \left(\sum_{j=2}^{o-1} w_{\beta, j}(x) + u \cdot w_{\beta, o}(x)\right), & o \ge 2. \end{cases}$$
- 同步评测纯残差门控消融版 **`RC-SAPS`**（$\beta=0, \gamma=0, \kappa \in \{0.0, 0.30, 0.50, 0.75, 1.00\}$）与完整版 **`RC-MEA-SAPS`**（两阶段或紧凑联合搜索避免调参过拟合与耗时爆炸），均支持 $\eta=0.5$（条件感知）与 $\eta=0.0$（纯规模）对比，优先报告 `RC-SAPS` 与 `RC-MEA-SAPS`；
- 严格校验退化不变性：$\kappa=\beta=\gamma=0 \implies \max |S_{\text{RC-MEA-SAPS}} - S_{\text{SAPS}}| < 10^{-12}$。

### 2. Step B 路线 1：`ConfTS-SAPS`（TMLR 2025 共形温度缩放启发）
- 在 $\mathcal{D}_{\text{tune}}$ 内部 5 折划分上，联合搜索保序温度 $t \in \{0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0\}$ 与 $\lambda \in [0.002..0.50]$（使用 $\hat{\pi}(x; t) = \operatorname{Softmax}(z(x)/t)$），最小化内层验证 `APSS`（同时记录 $\eta=0.5$ 变体或统一清晰标注目标）。
- 单元测试验证：任意 $t > 0$ 严格保持排序位置 $o(y, \hat{\pi}(x; t))$ 与 Top-1/Top-5 准确率 100% 不变。

### 3. Step B 路线 2：`Entmax-SAPS`（AISTATS 2025 1.5-Entmax 稀疏单纯形投影启发）
- 实现精确闭式 $O(K\log K)$ `entmax15(logits / t)`：
  对平移后降序向量 $\mathbf{h} = (\mathbf{s} - \max \mathbf{s})/2$，对支撑数 $\rho \in \{1,\dots,K\}$ 解 $\tau_\rho = (M_1(\rho) - \sqrt{\max(0, M_1(\rho)^2 - \rho(M_2(\rho) - 1))})/\rho$，取满足 $h_{(\rho)} > \tau_\rho$ 的最大 $\rho^*$，输出 $\tilde{\pi}_k = \max(0, s_k/2 - \tau_{\rho^*})^2$。
- 构造连续随机化非一致性得分（支撑内保留稀疏精确概率，支撑外 $\tilde{\pi}_{(j)} \equiv 0$ 无缝退化为名次惩罚 $\lambda$）：
  $$S_{\text{Entmax-SAPS}}(x, y, u) = \sum_{j=1}^{o-1} m_j(x) + u \cdot m_o(x), \qquad m_1(x) = \tilde{\pi}_{(1)}(x),\; m_j(x) = \tilde{\pi}_{(j)}(x) + \lambda\;\;(j \ge 2)$$
  在 $\mathcal{D}_{\text{tune}}$ 上联合搜索 $t \in \{0.75, 1.0, 1.5, 2.0\}$ 与 $\lambda \in [0.002..0.50]$。

### 4. Step B 路线 3：`Clustered-SAPS`（NeurIPS 2023/2024 类别难度聚类共形标定启发）
- 仅在 $\mathcal{D}_{\text{tune}}$ 上计算基准 `SAPS` 分数，对每个类别 $c$（若样本数 $\ge 5$）统计其经验 75% 分位数 $q_c^{\text{tune}}$，按分位数将 $K$ 个类别划分为 $M=4$ 个难度均衡簇 $\mathcal{G}_1,\dots,\mathcal{G}_4$（CIFAR-10 类别数较少取 $M=2$ 簇，稀缺类归入中位簇）。
- 在 $\mathcal{D}_{\text{cal}}$ 上对每个簇独立使用精确有限样本阶数 $k_m^* = \lceil(n_{\text{cal},m}+1)(1-\alpha)\rceil$ 标定簇阈值 $\hat{q}_{1-\alpha}^{(m)}$，测试时对候选类 $y$ 按 $S_{\text{SAPS}}(x, y, u) \le \hat{q}_{1-\alpha}^{(m(y))}$ 构造预测集，重点检验对 `WCCG_class`（最差类别覆盖缺口）的改善。

### 5. 融合路线：`ConfTS-RC-MEA-SAPS`
- 在 $\mathcal{D}_{\text{tune}}$ 内先由 `ConfTS-SAPS` 确定最优保序温度 $t^*$，在缩放后的概率 $\hat{\pi}(x; t^*)$ 上执行 `RC-MEA-SAPS` 分阶段网格搜索（阶段一搜索 $(\lambda, \kappa)$，阶段二在最优 $(\lambda^*, \kappa^*)$ 邻域精调 $(\beta, \gamma)$，保证运行高效且抑制高维调参方差）。

---

## 三、交付产物与验收要求

1. **新增单元测试（`tests/test_conformal.py`）**：
   - `test_entmax15_simplex_sparsity_and_rank_invariance`（验证非负、概率和 $=1\pm 10^{-10}$、尾部精确零稀疏、严格保序）；
   - `test_confts_rank_and_accuracy_invariance`；
   - `test_rc_saps_restores_highconf_singletons` & `test_rc_mea_saps_degeneracy_matches_saps`；
   - `test_clustered_saps_cluster_coverage`（验证各难度簇内满足有限样本覆盖保证）。
2. **汇总表格**：
   - `results/tables/round4_multi_route_comparison.csv`（涵盖 `LAC`, `APS`, `RAPS`, `SAPS`, `MEA-SAPS(eta=0.5)`, `RC-SAPS`, `RC-MEA-SAPS`, `ConfTS-SAPS`, `Entmax-SAPS`, `Clustered-SAPS`, `ConfTS-RC-MEA-SAPS` 在 CIFAR-100 与 CIFAR-10 四骨干、$\alpha \in \{0.05, 0.10\}$ 下的全部指标均值与标准差）；
   - `results/tables/round4_wilcoxon_vs_saps.csv`（10 种子配对 Wilcoxon 检验结果）；
   - `results/raw_runs/round4_per_seed.csv`。
3. **出版级双编码图表（300 DPI PNG + 矢量 PDF，逐张视觉检查）**：
   - `results/figures/fig7_deep_research_multi_route_benchmark.(png|pdf)`：三面板综合对比图——`(a)` CIFAR-100 四骨干多路线 `APSS ↓` 对比；`(b)` 高置信单点集恢复率（`highconf_singleton_rate ↑`）与类别最差覆盖缺口（`WCCG_class ↓`）双维度对比；`(c)` 多路线 `(APSS, ESCV)` 帕累托前沿全景。
4. **结构化反馈**：`task_books/feedback_round_04.json`。
