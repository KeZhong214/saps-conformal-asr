# 2024–2026 后 SAPS 时代共形预测改进方向深度文献调研报告

- **调研时间**：2026 年 12 月 21 日
- **调研主控**：Gemini Carbon (High)
- **基准目标论文**：Jianguo Huang, Huajun Xi, Linjun Zhang, Huaxiu Yao, Yue Qiu, Hongxin Wei, *Conformal Prediction for Deep Classifier via Label Ranking* (**SAPS**, ICML 2024, `arXiv:2310.06430`)

---

## 一、调研核心问题

ICML 2024 的 **Sorted Adaptive Prediction Sets（排序自适应预测集，SAPS）** 通过舍弃除 Top-1 之外的所有失校准 Softmax 概率、以线性名次惩罚 $(o - 2 + u)\lambda$ 构造非一致性得分，相比 **Adaptive Prediction Sets（自适应预测集，APS）** 在 CIFAR-100 上平均压缩预测集规模 53.0%。然而，结合我们 Round 01–03 的实证复现与 2024–2026 顶会后续文献，原版 `SAPS` 仍存在四类深刻的结构瓶颈：

1. **单点预测集坍塌（Singleton Collapse）**：在过自信深度分类器（如 `VGG-16-BN`、`ResNet-56`）上，高置信错分样本推高校准分位数 $\hat{q}_{1-\alpha} > 1 + \lambda$，导致即便 $\hat{\pi}_{(1)}(x) > 0.99$、残差概率质量 $R_1(x) = 1 - \hat{\pi}_{(1)}(x) < 0.01$ 的极易分样本也被迫输出 $|\mathcal{C}(x)| \ge 2$。
2. **传统校准与共形效率悖论（Calibration–Efficiency Paradox）**：交叉熵最优的 **Temperature Scaling（温度缩放）** 虽然降低了 **Expected Calibration Error（期望校准误差，ECE）**，却令 `APS` 预测集显著膨胀；但对于舍弃尾部概率的 `SAPS`，保序温度调整对 $\hat{\pi}_{(1)}(x; t)$ 的重塑方向与 `APS` 存在机制性差异。
3. **全支撑 Softmax 尾部噪声 vs. 局部概率几何截断困境**：`APS`/`RAPS` 累加全支撑 Softmax 长尾噪声导致集大小失控；`SAPS` 粗暴丢弃全部 $o \ge 2$ 概率又牺牲了 Top-2/Top-3 近邻双峰混淆的局部间隔几何。
4. **多类别难度异质性导致的类别条件欠覆盖**：单一全局阈值 $\hat{q}_{1-\alpha}$ 仅保证边缘覆盖率，在 100 类基准上最差类别覆盖缺口（`WCCG_class`）高达 18%–20%；同时，高维超参调优在有限样本下存在可量化的 **Tuning Bias（调参偏差）**。

---

## 二、2024–2026 顶会核心文献脉络与机理对照

| 文献与出处 | 核心方法 | 解决的瓶颈 | 数学核心机制 | 与本课题 `SAPS` 改进的衔接方式 |
| :--- | :--- | :--- | :--- | :--- |
| **Xi, Huang, Liu, Feng, Wei (TMLR 2025)**<br>*Does confidence calibration improve conformal prediction?* | **ConfTS**（共形温度缩放） | 传统交叉熵温度校准与共形预测集效率目标失配 | 冻结骨干网络，在独立调参划分上直接最小化共形效率差距损失 $\mathcal{L}_{\text{ConfTS}} = (\widehat{Q}_{1-\alpha}(t) - S(x,y;t))^2$ 以寻找最优保序温度 $t^*$ | **路线 1（`ConfTS-SAPS`）**：在 $\mathcal{D}_{\text{tune}}$ 上联合优化保序温度 $t$ 与 $\lambda$；因 $z/t$ 严格保序（Top-1/Top-5 准确率零损失），在过自信模型上压低误分样本首类置信度、显著拉低 $\hat{q}_{1-\alpha}$ 并大幅压缩 `APSS` |
| **Liu, Zeng, Huang, Zhuang, Vong, Wei (2024/2025)**<br>*C-Adapter: Adapting Deep Classifiers for Efficient Conformal Prediction Sets* | **C-Adapter** + **CDLoss** | 端到端 Conformal Training 损害原分类准确率 | 构造严格满足 **Intra Order-Preserving（类内保序）** 约束的轻量后置适配器，用平滑 Sigmoid 判别损失最大化错误标签与正确标签非一致性得分间隔 | 为 `ConfTS-SAPS` 与特征级无损后置调制提供理论背书：任何严格保序变换均可零损失保留原模型 Top-$k$ 准确率 |
| **AISTATS 2025**（集成于 `TorchCP` `Entmax` 模块）<br>*Sparse Activations as Conformal Predictors* | **$\gamma$-Entmax / Sparsemax Conformal** | Softmax 全支撑非零长尾噪声导致 `APS`/`RAPS` 膨胀 | 使用 $\alpha_{\text{ent}}=1.5$ **Entmax（稀疏单纯形投影）** 将长尾低分 logits 精确映射为 $0$，仅在活跃支撑集 $\mathcal{A}(x)$ 上保留连续概率几何 | **路线 2（`Entmax-SAPS`）**：闭式 $O(K\log K)$ 求解 `1.5-Entmax` 稀疏分布 $\tilde{\pi}(x)$，在活跃支撑内保留精确双峰概率差，在支撑外自动无缝切换为纯名次惩罚 $\lambda$ |
| **Ding, Angelopoulos, Bates, Jordan, Tibshirani (NeurIPS 2023/2024)**<br>*Class-Conditional Conformal Prediction with Many Classes* | **Clustered-CP**（聚类类别条件共形预测） | 多类别场景下单类 Mondrian 样本稀疏、全局阈值导致难类严重欠覆盖 | 在独立数据上按类别得分分位数将 $K$ 个类别聚为 $M$ 个难度簇，对每个簇独立标定有限样本精确分位数 $\hat{q}_{1-\alpha}^{(m)}$ | **路线 3（`Clustered-SAPS`）**：严格在 $\mathcal{D}_{\text{tune}}$ 上按类别难度分位数划分 $M=4$ 簇，在 $\mathcal{D}_{\text{cal}}$ 上分簇标定 $\hat{q}_{1-\alpha}^{(m)}$，显著压缩类别条件欠覆盖缺口 `WCCG_class` |
| **Zeng, Liu, Jing, Wei (ICML 2025)**<br>*Parametric Scaling Law of Tuning Bias in Conformal Prediction* | 调参偏差参数标度律理论 | 超参数搜索复用校准集导致可交换性破损与覆盖偏差 | 证明调参偏差随超参空间维度增大而上升、随校准集规模 $n$ 增大而衰减，为低维参数化与严格三集分离提供理论下界 | 指导我们坚持 $\mathcal{D}_{\text{tune}} / \mathcal{D}_{\text{cal}} / \mathcal{D}_{\text{test}}$ 严格三集互斥，并优先采用低维（1–3 参）高效机制避免过拟合调参集 |

---

## 三、面向 Round 04 实验验证的五条候选改进路线总结

结合本课题自研理论诊断与上述 2024–2026 顶会文献，Round 04 将在同一严格无泄漏 10 种子协议下开展多路线横向实证擂台赛：
1. **自研反坍塌路线（`RC-SAPS` & `RC-MEA-SAPS`）**：引入有界残差概率质量门控 $\psi_\kappa(x) = \operatorname{clip}\bigl((\frac{R_{\text{ref}}+\tau}{1-\hat{\pi}_{(1)}(x)+\tau})^\kappa, 0.25, 8.0\bigr)$，直接打破过自信网络单点预测集坍塌阈值 $1+\lambda$，并与局部间隔 $w_{\beta,j}(x)$ 及标准化熵 $\phi_\gamma(x)$ 结合。
2. **文献路线 1（`ConfTS-SAPS`，TMLR 2025 启发）**：保序共形温度缩放与 `SAPS` 联合调参。
3. **文献路线 2（`Entmax-SAPS`，AISTATS 2025 启发）**：1.5-Entmax 稀疏单纯形投影与名次惩罚混合非一致性得分。
4. **文献路线 3（`Clustered-SAPS`，NeurIPS 2023/2024 启发）**：面向多类别公平性的难度聚类分簇共形标定。
5. **融合路线（`ConfTS-RC-MEA-SAPS`）**：先通过保序共形温度压低过自信校准阈值，再叠加残差门控与间隔熵自适应排序得分，检验两条最优路线是否具备协同增益。
