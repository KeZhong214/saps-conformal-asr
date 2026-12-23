# 实验任务书 Round 02：SAPS 局限性实证诊断、MEA-SAPS 改进算法消融与跨场景拓展实验

- **签发主控模型**：Gemini Carbon (High)
- **指定执行子代理**：`helium_experimenter` (`Gemini Helium (High)`)
- **前置依赖**：Round 01 已通过 `carbon_scientific_auditor` 审计
- **项目根目录**：`.`

---

## 一、原算法（SAPS）局限性的实证诊断实验

在 CIFAR-100（重点展示 `ResNet-56` 与 `VGG-16-BN`，$\alpha = 0.10$）上对已复现的 `SAPS` 进行细粒度分层诊断：
1. **双峰近邻混淆、弥散高熵失衡与“单点集坍塌（Singleton Collapse）”诊断**：
   计算每个测试样本的 Top-2 概率间隔 $m_{12}(x) = \hat{\pi}_{(1)}(x) - \hat{\pi}_{(2)}(x)$ 与归一化香农预测熵 $\tilde{H}(x) = -\frac{1}{\ln K}\sum_{k=1}^{K}\hat{\pi}_{(k)}(x)\ln(\hat{\pi}_{(k)}(x) + 10^{-12}) \in [0, 1]$。
   - 按 $\tilde{H}(x)$ 划分为 5 个等频分位桶，以及构造**双峰混淆子集**（$m_{12}(x) < 0.15$ 且 $\hat{\pi}_{(1)}(x) + \hat{\pi}_{(2)}(x) > 0.70$），定量测量原版固定常数 $\lambda$ 的 `SAPS` 在低熵样本上的过度覆盖/预测集冗余，以及在高熵与双峰子集上的条件欠覆盖缺口；
   - **显式诊断“单点集坍塌”现象（Carbon Round 1 审计发现）**：统计过自信骨干（`VGG-16-BN`、`ResNet-56`）上 $\hat{q}_{1-\alpha} > 1 + \lambda$ 发生的种子比例，以及高置信度样本（$\hat{\pi}_{(1)}(x) > 0.99$）被原版 `SAPS` 强制输出 $|\mathcal{C}(x)| \ge 2$ 的比例（Singleton Rate = $|\{i : |\mathcal{C}(x_i)| = 1\}|/n$），并与 `MEA-SAPS` 对比。将诊断结果保存至 `results/tables/saps_bottleneck_diagnosis.csv`。

---

## 二、提出改进算法：MEA-SAPS（间隔与熵自适应排序预测集）

### 1. 数学定义（严格保持可交换性与区间连续性）
针对固定常数惩罚 $\lambda$ 忽略局部次优间隔与全局不确定性弥散度的结构缺陷，定义 **MEA-SAPS（Margin- and Entropy-Adaptive SAPS）** 非一致性得分：
$$S_{\text{MEA-SAPS}}(x, y, u; \hat{\pi}) = \begin{cases} u \cdot \hat{\pi}_{(1)}(x), & o(y, \hat{\pi}(x)) = 1, \\[4pt] \hat{\pi}_{(1)}(x) + \lambda \cdot \phi_{\gamma}(x) \cdot \left(\sum_{j=2}^{o(y,\hat{\pi}(x))-1} w_{\beta, j}(x) + u \cdot w_{\beta, o(y,\hat{\pi}(x))}(x)\right), & o(y, \hat{\pi}(x)) \ge 2, \end{cases}$$
其中：
- **相对首类置信度落差与边际步长权重**：
  $$\delta_j(x) = \frac{\hat{\pi}_{(1)}(x) - \hat{\pi}_{(j)}(x)}{\hat{\pi}_{(1)}(x) + 10^{-12}} \in [0, 1], \qquad w_{\beta, j}(x) = (1 - \beta) + \beta \cdot \delta_j(x) \in [1 - \beta, 1], \quad \beta \in [0, 1)$$
  当次优类别与 Top-1 接近持平时（双峰混淆，$\delta_2 \approx 0$），步长权重平滑收缩至 $1-\beta$，避免漏掉高可能次优类；进入失真长尾噪声区后（$\delta_j \to 1$），权重自动恢复为 1，防止失校准尾部概率污染。
- **尺度不变标准化熵调制因子（适配不同熵量纲骨干与跨模态数据集）**：
  $$z_H(x) = \operatorname{clip}\!\left(\frac{\bar{H}_{\text{tune}} - \tilde{H}(x)}{\sigma_{H,\text{tune}} + 10^{-6}},\; -3,\; 3\right), \qquad \phi_{\gamma}(x) = \exp\bigl(\gamma \cdot z_H(x)\bigr), \quad \gamma \ge 0$$
  **严格零泄漏要求**：$\bar{H}_{\text{tune}}$ 与 $\sigma_{H,\text{tune}}$ 必须仅在 $\mathcal{D}_{\text{tune}}$（以及内层 5 折搜索时仅在对应 `ic_idx` 校准半集）上估计并冻结，绝不触碰 $\mathcal{D}_{\text{cal}}$ 或 $\mathcal{D}_{\text{test}}$！由于骨干网络间熵尺度差异显著（如 `VGG-16-BN` 均值 0.0504 vs `RepVGG-A2` 均值 0.1791），标准化使同一超参网格 $\gamma \in \{0.0, 0.15, 0.30, 0.50, 0.75, 1.00\}$ 在视觉与表格模型上均具备尺度不变性，且当 $\gamma=0, \beta=0$ 时仍精确退化为原版 `SAPS`（$\phi_0(x)\equiv 1, w_{0,j}(x)\equiv 1$），有限样本双边边缘覆盖定理 $1-\alpha \le \mathbb{P}(Y_{n+1} \in \mathcal{C}(X_{n+1})) \le 1-\alpha + \frac{1}{n_{\text{cal}}+1}$ 原样成立。

### 2. 严格退化不变性检查与消融矩阵
- **数学退化校验**：验证当 $\beta = 0, \gamma = 0$ 时，$\max_{x,y,u} |S_{\text{MEA-SAPS}}(x,y,u) - S_{\text{SAPS}}(x,y,u)| < 10^{-7}$，结果写入 `results/raw_runs/degeneracy_check.json` 并在 `tests/test_conformal.py` 中新增断言测试。
- **调参准则（双目标对照，严防不公平对比）**：
  在 $\mathcal{D}_{\text{tune}}$ 内部 5 次划分上联合搜索 $(\lambda, \beta, \gamma)$：
  - `MEA-SAPS (eta=0.0)`：与原版 `SAPS` 完全相同的纯最小化 `APSS` 调参目标（严格公平对标）；
  - `MEA-SAPS (eta=0.5)`：条件覆盖感知复合目标 $\mathcal{J}_{\eta} = \text{APSS} \cdot (1 + \eta \cdot \text{ESCV})$，面向更优 `APSS–ESCV` 帕累托权衡。
- **完整组件消融（CIFAR-100 四骨干网络 × 10 种子，$\alpha = 0.10$ 与 $\alpha = 0.05$）**：
  1. `SAPS` ($\beta = 0, \gamma = 0$)
  2. `MEA-SAPS (Margin-only)` ($\beta \in \{0.25, 0.5, 0.75, 0.9\}, \gamma = 0$)
  3. `MEA-SAPS (Entropy-only)` ($\beta = 0, \gamma \in \{0.25, 0.5, 0.75, 1.0, 1.5\}$)
  4. `MEA-SAPS (Full, eta=0.0)`
  5. `MEA-SAPS (Full, eta=0.5)`
- **配对统计显著性检验**：在 10 个独立随机种子上，使用 `scipy.stats.wilcoxon` 计算 `MEA-SAPS` 相对 `SAPS`、`RAPS`、`APS` 在 `APSS`、`ESCV`、`SSCV` 上的差值均值与双侧 $p$-value，保存至 `results/tables/mea_saps_wilcoxon_tests.csv`。

---

## 三、两项自主拓展实验（回应“算法改进点 + 新应用场景”双要求）

### 拓展实验 A：概率失校准谱与图像失真分布偏移压力测试
1. **可控温度失校准谱（Miscalibration Spectrum）**：
   在 CIFAR-100（`ResNet-56`、`VGG-16-BN`）logits 上施加温度缩放 $z / T$，涵盖极端过自信至欠自信：$T \in \{0.3, 0.5, 1.0, 1.5, 2.5\}$ 以及在 $\mathcal{D}_{\text{tune}}$ 上拟合的最优温度缩放 $T_{\text{TS}}$，评估 5 种方法（`LAC`, `APS`, `RAPS`, `SAPS`, `MEA-SAPS`）的 `ECE`, `Coverage`, `APSS`, `ESCV`，输出 `results/tables/stress_temperature_sweep.csv`。
2. **图像失真分布偏移（CIFAR-100 Corruption Shift）**：
   在 CIFAR-100 测试图像上构造 3 类经典失真（`gaussian_noise`、`gaussian_blur`、`contrast_shift`，每类严重度 $s \in \{1, 2, 3\}$，外加 `clean` 基准 $s=0$），提取骨干模型真实前向推理 logits，分析分布偏移下各方法的覆盖率衰减与预测集响应特性（同时测试“纯干净校准 $\to$ 失真测试”与“混合域校准 $\to$ 失真测试”两种部署情形），输出 `results/tables/stress_corruption_shift.csv`。

### 拓展实验 B：新应用场景——跨范式迁移至多分类表格机器学习（GBDT vs. 深度 MLP）
原论文仅在视觉深度神经网络上验证 SAPS。本拓展实验将共形预测迁移至 **3 个多分类（$K \ge 6$）表格基准数据集**：
1. `Pendigits`（$K=10$，$N=10,992$，由 OpenML 缓存至 `data/tabular/`）；
2. `Satimage`（$K=6$，$N=6,430$，同上）；
3. `Letter`（$K=26$，$N=20,000$，通过 `sklearn.datasets.fetch_openml('letter', version=1, as_frame=True)` 拉取并缓存至 `机器学习期末报告/data/tabular/`，若网络异常可降级为 `sklearn.datasets.fetch_covtype` 分层抽样 20,000 行，$K=7$）。

在每个数据集上使用 50% 训练集分别训练两种典型机器学习范式模型：
- **梯度提升决策树**：`LightGBM` 多分类器；
- **过参数化深度表格网络**：3 层 PyTorch `MLP`（Hidden=256, ReLU, Cross-Entropy，在 RTX 5070 上训练）；
随后在剩余 50% 样本上执行 10 次独立随机划分（$\mathcal{D}_{\text{tune}}$ 20% / $\mathcal{D}_{\text{cal}}$ 40% / $\mathcal{D}_{\text{test}}$ 40%），全面对比 `LAC`, `APS`, `RAPS`, `SAPS`, `MEA-SAPS (eta=0.0)` 与 `MEA-SAPS (eta=0.5)` 的 `ECE`, `Coverage`, `APSS`, `ESCV`, `SSCV`，输出 `results/tables/tabular_extension_summary.csv`。

---

## 四、交付产物与图表规范

1. **核心表格**：
   - `results/tables/saps_bottleneck_diagnosis.csv`
   - `results/tables/mea_saps_main_comparison.csv`
   - `results/tables/mea_saps_ablation.csv`
   - `results/tables/mea_saps_wilcoxon_tests.csv`
   - `results/tables/stress_temperature_sweep.csv`
   - `results/tables/stress_corruption_shift.csv`
   - `results/tables/tabular_extension_summary.csv`
2. **出版级双编码图表（300 DPI PNG + 矢量 PDF，兼顾黑白打印辨识度，严禁文字遮挡）**：
   - `results/figures/fig3_saps_bottleneck_diagnosis.(png|pdf)`
   - `results/figures/fig4_mea_saps_ablation_pareto.(png|pdf)`
   - `results/figures/fig5_stress_temp_and_corruption.(png|pdf)`
   - `results/figures/fig6_tabular_cross_paradigm.(png|pdf)`
3. **结构化反馈**：`task_books/feedback_round_02.json`。
