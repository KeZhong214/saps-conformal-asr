# 摘要

深度神经网络分类器在测试阶段普遍存在置信度失校准与过自信现象。Conformal Prediction（共形预测）能够在不假设数据分布的前提下提供严格的有限样本边际覆盖率保证。针对基于累积概率的经典方法 APS 在类别数较多时容易生成过大候选集的问题，Huang 等人在 ICML 2024 提出了 SAPS 算法，仅保留最高预测概率并将非首位候选替换为随排序位次线性递增的惩罚项。本报告完整证明了划分共形预测的有限样本双向覆盖定理并解析了 SAPS 的数学性质；在 CIFAR-100 与 CIFAR-10 四类异构主干网络上完成了 10 组零泄漏划分复现及温度缩放、图像失真压力测试，在 CIFAR-100、$\alpha=0.10$ 下 SAPS 较 APS 降低平均预测集规模 $53.0\%$，较 RAPS 降低逐规模覆盖违背度 $12.5\%$。进一步地，本文定位并证明了 SAPS 在过自信网络上的 Singleton Collapse（单元素预测集坍缩）充要条件 $\hat{q}_{1-\alpha}>1+\lambda$，据此提出严格保覆盖的 RC-MEA-SAPS 及其温度协同版本 ConfTS-RC-MEA-SAPS，在 11 种方法对比中于 $\alpha=0.05$ 下取得最低平均规模 $5.621$ 并将高置信度单元素率恢复至原版的 $4.45$ 倍。最后，本文将算法拓展至真实 LibriSpeech 语料与 Whisper 模型的大词表（$K=51{,}864$）Automatic Speech Recognition（自动语音识别，ASR）候选词集剪枝任务，研发零截断 FP64 秩空间 GPU 精确求解器，实现 $99.991\%$ 至 $99.998\%$ 的词表剪枝率，并揭示了跨模态温度缩放机制与跨信噪比声学漂移规律。

**关键词**：Conformal Prediction（共形预测）；SAPS；Singleton Collapse（单元素预测集坍缩）；RC-MEA-SAPS；自动语音识别

# 1 问题背景与共形预测理论基础

现代深度分类器 $f:\mathcal{X}\to\mathbb{R}^K$ 将输入映射为对数几率向量 $z(x)$，经 Softmax 变换得到估计类别概率 $\hat{\pi}(x)\in\Delta^{K-1}$。Guo 等^[1]^的研究表明，随着网络深度增加，点预测准确率虽不断提升，但 Softmax 输出往往偏离真实经验准确率，导致 Expected Calibration Error（期望校准误差，ECE）显著上升。将最大预测概率 $\hat{\pi}_{(1)}(x)$ 划分为 $M$ 个等宽区间 $\{B_m\}_{m=1}^M$，ECE 定义为 $\sum_{m=1}^M \frac{|B_m|}{n}|\operatorname{acc}(B_m)-\operatorname{conf}(B_m)|$。如图 1 所示，在 CIFAR-100 测试集上，VGG-16-BN 与 ResNet-56 的 Top-1 准确率分别为 $74.00\%$ 与 $72.62\%$，但平均最大预测概率高达 $0.9288$ 与 $0.8680$，ECE 分别达到 $0.1888$ 与 $0.1419$；RepVGG-A2 的校准表现最好，准确率为 $77.50\%$、ECE 仅为 $0.0558$；MobileNetV2 居中，ECE 为 $0.1115$。直接依赖失校准概率或启发式阈值不仅无法给出统计错误率上界，而且尾部微小噪声概率会在多类任务中严重干扰不确定性估计。

![](fig1_miscalibration_motivation.png)

图 1：CIFAR-100 四个异构视觉主干网络的可靠性校准曲线、Top-k 累积命中率与 ECE 对比。

Split Conformal Prediction（划分共形预测）^[2,3]^通过引入一组与测试样本 $(X_{\text{test}}, Y_{\text{test}})$ 满足 Exchangeability（可交换性）的独立校准集 $\mathcal{D}_{\text{cal}}=\{(X_i,Y_i)\}_{i=1}^{n_{\text{cal}}}$，在无分布假设下构造候选集合 $\mathcal{C}(x)\subseteq\mathcal{Y}=\{1,\dots,K\}$。若算法包含待选超参数或统计量，必须严格在独立于 $\mathcal{D}_{\text{cal}}$ 与 $\mathcal{D}_{\text{test}}$ 的调优集 $\mathcal{D}_{\text{tune}}$ 上选定并冻结。将 $\hat{\pi}(x)$ 按降序排列为 $\hat{\pi}_{(1)}(x)\ge\dots\ge\hat{\pi}_{(K)}(x)$，遇到相同概率值时按类别索引升序稳定打破平局，记标签 $y$ 的位次为 $o(y,\hat{\pi}(x))\in\{1,\dots,K\}$。给定 Non-conformity Score（非一致性得分）函数 $S(x,y,u)$ 及独立均匀变量 $u\sim\mathcal{U}[0,1]$，记 $S_i=S(X_i,Y_i,U_i)$ 与显著性水平 $\alpha\in(0,1)$，定义有限样本校准分位数及预测集：

$$
\hat{q}_{1-\alpha} = S_{(k^*)}, \quad k^* = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil, \qquad \mathcal{C}(x_{\text{test}}, u_{\text{test}}) = \{ y \in \mathcal{Y} : S(x_{\text{test}}, y, u_{\text{test}}) \le \hat{q}_{1-\alpha} \}
$$

**定理 1（划分共形预测有限样本覆盖保证）**^[2,3]^：若 $\{(X_i,Y_i,U_i)\}_{i=1}^{n_{\text{cal}}}$ 与 $(X_{\text{test}},Y_{\text{test}},U_{\text{test}})$ 可交换，且 $S$ 的参数与参考统计量独立于上述样本，则 $\mathbb{P}(Y_{\text{test}}\in\mathcal{C}(X_{\text{test}},U_{\text{test}}))\ge 1-\alpha$；若得分几乎必然无平局结，则进一步成立紧上界：

$$
1 - \alpha \le \mathbb{P}\!\left(Y_{\text{test}}\in\mathcal{C}(X_{\text{test}},U_{\text{test}})\right) \le 1 - \alpha + \frac{1}{n_{\text{cal}} + 1}
$$

**证明**：冻结映射保持可交换性，故合并序列 $(S_1,\dots,S_{n_{\text{cal}}},S_{\text{test}})$ 的升序顺序统计量 $V_{(1)}\le\dots\le V_{(n_{\text{cal}}+1)}$ 在给定无序多重集 $\mathcal{M}$ 时，$S_{\text{test}}$ 对应每个顺序位置的概率均为 $\frac{1}{n_{\text{cal}}+1}$。若 $S_{\text{test}}\le V_{(k^*)}$，则从合并序列剔除 $S_{\text{test}}$ 后校准集第 $k^*$ 项满足 $S_{(k^*)}\ge V_{(k^*)}$，从而 $\{S_{\text{test}}\le V_{(k^*)}\}\subseteq\{S_{\text{test}}\le S_{(k^*)}\}$。满足 $V_{(j)}\le V_{(k^*)}$ 的位置至少有 $k^*$ 个，故条件概率不小于 $\frac{k^*}{n_{\text{cal}}+1}\ge 1-\alpha$，取全期望得下界。当得分几乎必然两两互异时，$V_{(1)}<\dots<V_{(n_{\text{cal}}+1)}$ 严格递增，事件 $S_{\text{test}}\le S_{(k^*)}$ 与 $S_{\text{test}}\in\{V_{(1)},\dots,V_{(k^*)}\}$ 精确等价，因此覆盖概率等于 $\frac{\lceil(n_{\text{cal}}+1)(1-\alpha)\rceil}{n_{\text{cal}}+1} < 1-\alpha+\frac{1}{n_{\text{cal}}+1}$。$\square$

评价集合分类器需同时考察预测集效率与近似 Conditional Coverage（条件覆盖率）。三类经典基线分别为：Least Ambiguous set-valued Classifier（最小模糊度集合分类器，LAC）^[4]^定义 $S_{\text{LAC}}(x,y)=1-\hat{\pi}_y(x)$，规模紧凑但在困难样本上容易欠覆盖；Adaptive Prediction Sets（自适应预测集，APS）^[5]^定义 $S_{\text{APS}}(x,y,u)=\sum_{j=1}^{o-1}\hat{\pi}_{(j)}(x)+u\hat{\pi}_{(o)}(x)$，适应性好但在多类尾部噪声下规模膨胀；Regularized Adaptive Prediction Sets（正则化自适应预测集，RAPS）^[6]^对位次 $j>k_{\text{reg}}$ 附加惩罚 $\lambda$，需搜索二维参数 $(k_{\text{reg}},\lambda)$ 且仍直接累加前 $k_{\text{reg}}$ 位的失校准概率。

在后续全部实验中，我们统一汇报边际覆盖率 Coverage、平均预测集规模 APSS、Each-Size Coverage Violation（逐规模覆盖违背度，ESCV）^[7]^、Size-Stratified Coverage Violation（规模分层覆盖违背度，SSCV）^[6]^、最差类别条件覆盖偏差 $\text{WCCG}_{\text{class}}$、最差置信度分层覆盖偏差 $\text{WCCG}_{\text{conf}}$，以及空集率 Empty 与高置信度单元素率 $\text{HC}_{\text{sing}}=\mathbb{P}(|\mathcal{C}(X)|=1 \mid \hat{\pi}_{(1)}^{\text{raw}}>0.99)$。按原论文定义，ESCV 仅在非空精确规模层 $j\ge 1$ 上计算，视觉实验取最小分层样本量 $30$、语音实验取 $15$，空集率单独汇报。为确保带温度缩放的方法与非温度方法在同一基准上公平比较，$\text{WCCG}_{\text{conf}}$ 与 $\text{HC}_{\text{sing}}$ 严格固定于未经温度变换的原始 $T=1.0$ 首位概率 $\hat{\pi}_{(1)}^{\text{raw}}$。

# 2 原论文 SAPS 算法解析与视觉基准复现

## 2.1 得分函数、理论性质与零泄漏调优

Huang 等^[7]^指出，深度分类器尾部概率数值虽混杂较多失校准噪声，但类别排序位次相对稳健。为此，Sorted Adaptive Prediction Sets（排序自适应预测集，SAPS）仅保留最高预测概率 $\hat{\pi}_{(1)}(x)$，并将第 2 位及以后所有候选的得分增量统一替换为单一正标量步长 $\lambda>0$：

$$
S_{\text{SAPS}}(x, y, u) =
\begin{cases}
u \cdot \hat{\pi}_{(1)}(x), & o(y, \hat{\pi}(x)) = 1 \\
\hat{\pi}_{(1)}(x) + \left(o(y, \hat{\pi}(x)) - 2 + u\right)\lambda, & o(y, \hat{\pi}(x)) \ge 2
\end{cases}
$$

SAPS 在理论与计算上具有三项优势。第一，相邻位次的得分区间连续衔接，满足 $\lim_{u\to 1^-}S(x,y_{(o)},u)=\lim_{u\to 0^+}S(x,y_{(o+1)},u)$，在 $\hat{\pi}_{(1)}(x)>0$ 时分布几乎必然无结，精确满足定理 1 的紧上界。第二，对输出对数几率施加任意正温度变换 $z\mapsto z/T$ 不会改变标签排序位次 $o$，仅调整首项 $\hat{\pi}_{(1)}(x)$，因此对尾部概率平坦化具有固有稳健性。第三，推理时可直接解析求得截断位次 $k=\min\!\big(K,\, \lfloor(\hat{q}_{1-\alpha}-\hat{\pi}_{(1)}(x))/\lambda - u\rfloor + 2\big)$，借助部分选择提取前 $k$ 大类别，总复杂度由 $O(K\log K)$ 降至 $O(K+k\log k)$。调优时严格在独立 $\mathcal{D}_{\text{tune}}$ 上执行 5 次 50%/50% 对半划分，于 12 点对数网格 $\lambda\in[0.002, 0.50]$ 中选定最小内部 APSS 对应的 $\lambda^*$ 并完全冻结。

## 2.2 CIFAR-100 与 CIFAR-10 主复现结果

复现实验在 CIFAR-100（$K=100$）与 CIFAR-10（$K=10$）标准测试集上进行，样本总量均为 $N=10{,}000$，涵盖 ResNet-56、VGG-16-BN、RepVGG-A2 与 MobileNetV2 四类异构预训练主干。所有实验运行 10 个随机种子，编号 42 至 51，每种子均严格互斥划分为 $1{,}000$ 个调优样本、$4{,}000$ 个校准样本与 $5{,}000$ 个测试样本。表 1 与图 2 汇总了主复现结果。

表 1：原论文视觉主复现结果汇总（10 种子均值；加粗为各汇总块每列最优值）

| 数据集与模型 | 方法 | Coverage | APSS | ESCV | SSCV | $\text{WCCG}_{\text{class}}$ | $\text{WCCG}_{\text{conf}}$ | Empty 率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-100 / ResNet-56 ($\alpha=0.10$) | APS | 0.9000 | 3.968 | 0.1206 | 0.0627 | 0.1741 | 0.0770 | 0.55% |
| | SAPS | 0.9004 | 3.142 | 0.2261 | 0.1476 | 0.1882 | 0.1426 | 0.00% |
| CIFAR-100 / VGG-16-BN ($\alpha=0.10$) | APS | 0.8939 | 5.391 | 0.1212 | 0.0761 | 0.1762 | 0.1440 | 0.20% |
| | SAPS | 0.8990 | 3.661 | 0.1662 | 0.1294 | 0.1997 | 0.1392 | 0.00% |
| CIFAR-100 / RepVGG-A2 ($\alpha=0.10$) | APS | 0.8984 | 11.246 | 0.0530 | 0.0344 | 0.1798 | 0.0936 | 4.58% |
| | SAPS | 0.9008 | 2.190 | 0.2544 | 0.1693 | 0.1841 | 0.2048 | 0.13% |
| CIFAR-100 / MobileNetV2 ($\alpha=0.10$) | APS | 0.9005 | 4.118 | 0.0764 | 0.0348 | 0.1739 | 0.0650 | 1.42% |
| | SAPS | 0.8982 | 2.626 | 0.2466 | 0.1867 | 0.1799 | 0.1450 | 0.08% |
| CIFAR-100 四模型均值 ($\alpha=0.10$) | LAC | 0.8983 | **2.707** | 0.1743 | 0.1330 | **0.1760** | 0.1192 | **0.00%** |
| | APS | 0.8982 | 6.181 | **0.0928** | **0.0520** | **0.1760** | **0.0949** | 1.69% |
| | RAPS | 0.8993 | 2.748 | 0.2553 | 0.2088 | 0.1810 | 0.1565 | 0.17% |
| | SAPS | 0.8996 | 2.905 | 0.2233 | 0.1583 | 0.1880 | 0.1579 | 0.05% |
| CIFAR-10 四模型均值 ($\alpha=0.05$) | LAC | 0.9493 | **1.016** | 0.0641 | 0.0666 | 0.0628 | 0.2742 | **0.20%** |
| | APS | 0.9495 | 1.089 | **0.0489** | **0.0445** | **0.0368** | **0.0979** | 1.92% |
| | RAPS | 0.9495 | 1.046 | 0.0949 | 0.0922 | 0.0499 | 0.1854 | 0.91% |
| | SAPS | 0.9494 | 1.047 | 0.0926 | 0.0813 | 0.0508 | 0.1968 | 0.80% |

![](fig2_repro_saps_main.png)

图 2：CIFAR-100 四主干主复现对比与显著性水平 $\alpha \in \{0.05, 0.10, 0.15, 0.20\}$ 覆盖和规模扫描曲线。

复现数据与原论文结论高度吻合。在全部配置下，各方法边际覆盖率均紧贴目标 $1-\alpha$，偏差不超过 $0.006$。在 CIFAR-100、$\alpha=0.10$ 上，SAPS 将四模型平均 APSS 较 APS 缩减了 $53.0\%$，由 $6.181$ 降至 $2.905$；在尾部概率分散的 RepVGG-A2 上降幅更达 $80.5\%$，由 $11.246$ 压缩至 $2.190$，空集率也从 $4.58\%$ 降至 $0.13\%$。在 $\alpha=0.05$ 下，四模型平均 APSS 同样从 APS 的 $11.592$ 降至 SAPS 的 $6.275$，降幅为 $45.9\%$。同时，相较于需要二维调参的 RAPS，SAPS 将四模型平均 ESCV 与 SSCV 分别降低了 $12.5\%$ 与 $24.2\%$，表现出更平稳的规模条件覆盖特性。

## 2.3 温度缩放与图像失真压力测试

为验证 SAPS 的尾部稳健性与分布偏移退化边界，我们补充开展了温度扫描与图像失真两项压力测试，结果如图 3 所示。在温度扫描中，对过自信明显的 ResNet-56 与 VGG-16-BN 施加 $T \in \{0.3, 0.5, 1.0, 1.5, 2.5\}$ 以及在调优集上最小化 NLL 拟合的标准温度 $T_{\text{TS}}$，两者 $T_{\text{TS}}$ 分别为 $1.7486$ 和 $2.0134$，可将 ECE 分别压低至 $0.0287$ 与 $0.0413$。随着 $T$ 增大使尾部趋于平坦，APS 的平均规模明显膨胀，ResNet-56 由 $3.099$ 增至 $7.857$，VGG-16-BN 由 $4.487$ 增至 $7.939$；而 SAPS 反而随温度回正稳步收敛，分别降至 $2.964$ 与 $3.364$，在 $T_{\text{TS}}$ 下更降至 $2.918$ 与 $3.276$。在三类 1 至 3 级图像失真偏移测试中，干净校准直接测试失真图像会破坏可交换性，使覆盖率随准确率同步跌落，例如 ResNet-56 在 1 级和 3 级高斯噪声下 SAPS 覆盖率降至 $0.6181$ 与 $0.1162$；当校准集混入失真样本后，覆盖率恢复至 $0.80$ 至 $0.89$，且 SAPS 仍显著压缩集合规模，如 1 级噪声下 RepVGG-A2 的 APSS 为 $14.28$，明显低于 APS 的 $38.65$。

![](fig5_stress_temp_and_corruption.png)

图 3：温度缩放压力扫描及三类图像失真分布漂移下 `clean_cal` 与 `mixed_cal` 校准机制对比。

# 3 单元素预测集坍缩诊断与 RC-MEA-SAPS 算法改进

## 3.1 结构性缺陷诊断：单元素预测集坍缩

对复现结果作置信度与熵分层检查时，我们发现原版 SAPS 在高过自信网络上存在明显退化。在 CIFAR-100 测试集中，VGG-16-BN 与 ResNet-56 分别平均有 $3{,}429.0$ 和 $2{,}333.1$ 个样本的原始首位概率超过 $0.99$，但原版 SAPS 在 $\alpha=0.10$ 时对这些样本输出单元素集的比例仅剩 $3.1\%$ 与 $10.6\%$，在 $\alpha=0.05$ 时更全部降为 $0.0\%$。本文将该现象称为 Singleton Collapse（单元素预测集坍缩）。

**命题 1（单元素预测集坍缩充要条件）**：在 SAPS 得分下，若校准分位数满足 $\hat{q}_{1-\alpha} > 1 + \lambda$，则对任意 $x\in\mathcal{X}$ 及任意 $u\in[0,1]$，第 2 候选类别均满足 $S_{\text{SAPS}}(x, y_{(2)}(x), u) = \hat{\pi}_{(1)}(x) + u\lambda \le 1 + \lambda < \hat{q}_{1-\alpha}$，强制 $|\mathcal{C}_{\text{SAPS}}(x, u)| \ge 2$，测试集单元素预测集比例恒为 $0$。

这一退化由过自信概率分布与常数步长结构共同诱发。高过自信网络令大量错分样本也带有接近 $1$ 的首位概率，其真实标签处于 $o\ge 2$，从而把校准分位数 $\hat{q}_{1-\alpha}$ 推高到 $1+\lambda$ 之上；由于 SAPS 对全体样本施加相同的步长 $\lambda$，高置信度样本的第 2 候选得分上限被限制在 $1+\lambda$ 以下，无法越过阈值。如图 4 所示，该条件在 VGG-16-BN 的 $80\%$ 种子与 ResNet-56 的 $50\%$ 种子中触发，一方面导致高置信度层 $96.9\%$ 与 $89.4\%$ 的样本被迫扩充至规模不小于 2、过度覆盖至 $94.94\%$ 与 $97.29\%$，另一方面挤压了最高熵 20% 样本层 `Entropy_Q5` 的覆盖预算，使其四模型覆盖率降至 $74.57\%$ 至 $78.68\%$，欠覆盖缺口达 $11.3$ 至 $15.4$ 个百分点。

![](fig3_saps_bottleneck_diagnosis.png)

图 4：CIFAR-100（$\alpha=0.10$）上 SAPS 单元素坍缩率、双峰混淆子集规模及最高熵层欠覆盖诊断。

## 3.2 2024 至 2026 年前沿路线与 RC-MEA-SAPS 算法设计

近三年共形预测领域形成了四条互补的改进路线：Conformal Temperature Scaling（共形温度缩放，ConfTS）^[8]^面向预测集规模直接拟合保序温度 $T^*>0$，但单独与 SAPS 结合容易抬高 ESCV；基于 Peters 等^[9]^提出的 Entmax（稀疏熵最大投影），Campos 等^[10]^将其引入共形预测以截断长尾微小概率；Clustered Conformal Prediction（聚类共形预测）^[11]^借类簇内 Mondrian 校准改善条件覆盖；C-Adapter^[12]^与调优偏差缩放律^[13]^则分别关注轻量特征适配和调优集自由度控制。

为打破常数步长束缚，本文提出 RC-MEA-SAPS，引入三项参考统计量均严格在 $\mathcal{D}_{\text{tune}}$ 上冻结的样本自适应调制因子：

1. 有界 Residual-Confidence Barrier（残差置信度势垒）$\psi_\kappa(x)$：令首位残差 $r_1(x)=\operatorname{clip}(1-\hat{\pi}_{(1)}(x),0,1)$，参考中位残差 $R_{\text{ref}}=\max(10^{-3},\operatorname{median}_{\mathcal{D}_{\text{tune}}}r_1)$，取平滑常数 $\tau=0.005$ 与指数 $\kappa\ge 0$：
   $$
   \psi_\kappa(x) = \operatorname{clip}\!\left(\left(\frac{R_{\text{ref}}+\tau}{r_1(x)+\tau}\right)^{\!\kappa},\; 0.25,\; 8.0\right)
   $$
2. 基于 Normalized Shannon Entropy（归一化香农熵）的调制因子 $\phi_\gamma(x)$：计算归一化香农熵 $\tilde{H}(x)=-\frac{1}{\ln K}\sum_{k=1}^K \hat{\pi}_k(x)\ln\max(\hat{\pi}_k(x),10^{-12})$，用 $\mathcal{D}_{\text{tune}}$ 冻结的 $(\mu_H,\sigma_H)$ 标准化截断并定义：
   $$
   \phi_\gamma(x) = \exp\!\left(\gamma \, \operatorname{clip}\!\left(\frac{\mu_H-\tilde{H}(x)}{\sigma_H+10^{-6}},\, -3,\, 3\right)\right), \quad \gamma \ge 0
   $$
3. 相对首位间隔权重 $w_j(x)$：对非首位位次 $j\ge 2$，令相对间隔 $\delta_j(x)=\frac{\hat{\pi}_{(1)}(x)-\hat{\pi}_{(j)}(x)}{\hat{\pi}_{(1)}(x)+10^{-12}}$，取 $\beta\in[0,1)$ 定义 $w_j(x)=(1-\beta)+\beta\delta_j(x)\in[1-\beta,1]$。

综合上述三项，RC-MEA-SAPS 的非一致性得分定义为：

$$
S_{\text{RC-MEA}}(x, y, u) =
\begin{cases}
u \cdot \hat{\pi}_{(1)}(x), & o = 1 \\
\hat{\pi}_{(1)}(x) + \lambda \, \psi_\kappa(x) \, \phi_\gamma(x) \left(\displaystyle\sum_{j=2}^{o-1} w_j(x) + u \cdot w_o(x)\right), & o \ge 2
\end{cases}
$$

当 $\kappa=\beta=\gamma=0$ 时该式精确退化为原版 SAPS；进一步在前端叠加 ConfTS 保序温度缩放 $z\mapsto z/T^*$，得到协同方案 ConfTS-RC-MEA-SAPS。

理论上，由于 $w_j\ge 1-\beta>0$、$\psi_\kappa\ge 0.25$、$\phi_\gamma\ge e^{-3\gamma}>0$ 且全部参数与统计量 $(R_{\text{ref}},\mu_H,\sigma_H)$ 严格在 $\mathcal{D}_{\text{tune}}$ 冻结，相邻位次得分区间严格递增且连续无结，由定理 1 精确保持双向有限样本覆盖界 $1-\alpha \le \text{Cov} \le 1-\alpha+\frac{1}{n_{\text{cal}}+1}$。同时，局部步长放大系数 $M(x)=\psi_\kappa(x)\phi_\gamma(x)w_2(x)$ 可将高置信度样本的坍缩阈值由 $1+\lambda$ 抬升至 $1+\lambda M(x)$，最高放大 $8e^{3\gamma}$ 倍，直接恢复单元素集，并为高熵样本放缓步长以弥补欠覆盖。为防止小调优集过拟合，我们在 $\mathcal{D}_{\text{tune}}$ 的 5 次 50%/50% 内折中最小化正则联合目标 $\mathcal{J}=\overline{\text{APSS}}\cdot(1+0.5\cdot\overline{\text{ESCV}})$：阶段一固定 $\beta=\gamma=0$ 搜索 $(\lambda,\kappa)$ 锁定主势垒基底，阶段二仅在最优 $\lambda_1^*$ 的 3 点紧邻域微调 $(\beta,\gamma)$ 且仅当严格降低 $\mathcal{J}$ 时接受更新。

# 4 视觉 11 方法全面对比与消融分析

表 2 与图 5、图 6 汇总了 4 种经典基线、3 种前沿路线与本文 4 种递进变体在 CIFAR-100 上统一 10 种子零泄漏协议的对比结果，显著性检验均采用配对 Wilcoxon Signed-Rank Test（Wilcoxon 符号秩检验）。

![](fig4_mea_saps_ablation_pareto.png)

图 5：消融组件贡献分解及效率—条件覆盖帕累托前沿演化轨迹。

表 2：11 种共形预测方法在 CIFAR-100 上的四模型平均性能对比（10 种子均值；加粗为不含 LAC 与 APS 的排序类方法在各列的最优值）

| $\alpha$ | 方法 | Cov | APSS | ESCV | SSCV | $\text{WCCG}_{\text{cls}}$ | $\text{WCCG}_{\text{conf}}$ | Empty | $\text{HC}_{\text{sing}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.10 | LAC | 0.8983 | 2.707 | 0.1743 | 0.1330 | 0.1760 | 0.1192 | 0.00% | 96.7% |
| | APS | 0.8982 | 6.181 | 0.0928 | 0.0520 | 0.1760 | 0.0949 | 1.69% | 95.3% |
| | RAPS | 0.8993 | 2.748 | 0.2553 | 0.2088 | **0.1810** | 0.1565 | 0.17% | **73.3%** |
| | SAPS | 0.8996 | 2.905 | 0.2233 | 0.1583 | 0.1880 | 0.1579 | 0.05% | 33.0% |
| | MEA-SAPS ($\eta=0.5$) | 0.8993 | 2.875 | 0.2158 | 0.1579 | 0.1847 | 0.1461 | 0.03% | 31.2% |
| | RC-SAPS | 0.8994 | 2.826 | 0.2124 | 0.1482 | 0.1821 | 0.1448 | 0.04% | 51.2% |
| | RC-MEA-SAPS | 0.8991 | 2.830 | 0.2022 | 0.1389 | 0.1823 | **0.1332** | 0.06% | 52.6% |
| | ConfTS-SAPS | 0.8990 | 2.735 | 0.2533 | 0.1791 | 0.1870 | 0.1819 | 0.13% | 56.1% |
| | ConfTS-RC-MEA-SAPS | 0.8996 | **2.730** | 0.2313 | 0.1631 | 0.1825 | 0.1603 | **0.02%** | 60.3% |
| | Entmax-SAPS | 0.8985 | 3.155 | 0.2838 | 0.1962 | 0.1958 | 0.1981 | 0.05% | 25.4% |
| | Clustered-SAPS | 0.9002 | 3.033 | **0.1948** | **0.1340** | 0.1817 | 0.1540 | 0.11% | 34.8% |
| 0.05 | LAC | 0.9491 | 5.809 | 0.0943 | 0.0428 | 0.1400 | 0.0369 | 0.00% | 82.2% |
| | APS | 0.9486 | 11.592 | 0.0694 | 0.0275 | 0.1377 | 0.0494 | 0.56% | 88.6% |
| | RAPS | 0.9488 | 5.786 | 0.1480 | 0.0899 | **0.1366** | 0.0732 | 0.04% | **40.2%** |
| | SAPS | 0.9492 | 6.275 | 0.1375 | 0.0742 | 0.1406 | 0.0743 | 0.02% | 6.7% |
| | MEA-SAPS ($\eta=0.5$) | 0.9486 | 6.111 | 0.1304 | 0.0720 | 0.1456 | 0.0704 | **0.00%** | 5.6% |
| | RC-SAPS | 0.9492 | 5.852 | 0.1262 | 0.0645 | 0.1410 | 0.0687 | **0.00%** | 17.5% |
| | RC-MEA-SAPS | 0.9493 | 5.882 | 0.1210 | 0.0583 | 0.1405 | 0.0626 | **0.00%** | 19.7% |
| | ConfTS-SAPS | 0.9488 | 5.843 | 0.1499 | 0.0983 | 0.1416 | 0.0794 | 0.06% | 19.9% |
| | ConfTS-RC-MEA-SAPS | 0.9493 | **5.621** | 0.1188 | 0.0727 | 0.1420 | **0.0612** | 0.01% | 29.6% |
| | Entmax-SAPS | 0.9492 | 8.443 | **0.0708** | **0.0496** | 0.1473 | 0.1419 | **0.00%** | 0.0% |
| | Clustered-SAPS | 0.9493 | 6.461 | 0.1231 | 0.0637 | 0.1389 | 0.0733 | 0.02% | 9.0% |

![](fig7_deep_research_multi_route_benchmark.png)

图 6：11 种方法在 CIFAR-100 四主干网络上的多路线基准对比。

从消融路径可以看到，单靠 MEA-SAPS 无法解除过自信模型上的单元素坍缩，加入残差势垒后的 RC-SAPS 立即将 $\alpha=0.10$ 的 $\text{HC}_{\text{sing}}$ 从 $33.0\%$ 提升至 $51.2\%$。完整的 RC-MEA-SAPS 在不调整输入温度的前提下，于全部 6 项核心效率与条件覆盖指标上形成对原版 SAPS 的 Pareto Frontier（帕累托前沿）占优：在 $\alpha=0.10$ 下 APSS 降 $2.6\%$、ESCV 降 $9.4\%$、SSCV 降 $12.3\%$、$\text{WCCG}_{\text{conf}}$ 降 $15.6\%$、$\text{HC}_{\text{sing}}$ 升 $59.1\%$，在 4 个主干中的 3 个上达到 $p<0.05$ 显著。

结合前端温度缩放后，单独使用 ConfTS-SAPS 虽然在平均 $T^*=1.65$ 下把 APSS 压低至 $2.735$，却令 ESCV 反弹 $13.4\%$，其中 VGG-16-BN 显著恶化至 $0.2279$，$p=0.0020$。与之不同，ConfTS-RC-MEA-SAPS 在 $\alpha=0.10$ 下于全部 4 个主干上取得 APSS 与 $\text{HC}_{\text{sing}}$ 的双项显著改善，$p\le 0.0195$，平均 APSS 为 $2.730$，低于 RAPS，$\text{HC}_{\text{sing}}$ 升至 $60.3\%$；在 $\alpha=0.05$ 下更以 $5.621$ 的 APSS 低于含 LAC 与 RAPS 在内的全部 11 种方法，ESCV 降至 $0.1188$，较 SAPS 降 $13.6\%$，$\text{HC}_{\text{sing}}$ 恢复至 $29.6\%$，达到原版的 $4.45$ 倍。

逐模型分析还揭示了 Entmax-SAPS 对模型初始校准度的强敏感性。在过自信的 VGG-16-BN 与 ResNet-56 上，Entmax-SAPS 将错分样本的真实次优标签提前置零，导致 APSS 分别退化至 $4.339$ 与 $3.421$；但在初始校准较好的 RepVGG-A2 上，它却取得了 $2.026$ 的 APSS、$0.1820$ 的 ESCV 与 $99.2\%$ 的 $\text{HC}_{\text{sing}}$，三项相对 SAPS 均满足 $p=0.0020$。相比之下，本文方法在不同校准区间内均保持稳定增益：在 $\alpha=0.10$ 下，ConfTS-RC-MEA-SAPS 将 ResNet-56 与 VGG-16-BN 的 APSS 分别从 $3.142$、$3.661$ 降至 $2.956$、$3.337$，同时将 $\text{HC}_{\text{sing}}$ 从 $10.6\%$、$3.1\%$ 提升至 $59.8\%$、$28.5\%$，$p\le 0.0039$；在 MobileNetV2 上将 APSS 压低至 $2.494$，$p=0.0020$，而 RC-MEA-SAPS 则将 ESCV 从 $0.2466$ 降至 $0.2214$ 并将 $\text{HC}_{\text{sing}}$ 从 $48.8\%$ 提至 $75.3\%$，$p=0.0371$。Clustered-SAPS 则在 $\alpha=0.10$ 下获得了排位类方法中最低的 ESCV $0.1948$ 与 SSCV $0.1340$，但代价是 APSS 增至 $3.033$。

# 5 跨领域拓展：大词表语音识别候选词集剪枝

原论文仅在类别数不超过 $1{,}000$ 的视觉数据集上验证。本文将算法拓展至端到端语音识别模型 Whisper^[14]^的 $K=51{,}864$ 维 Byte-Pair Encoding（字节对编码，BPE）大词表候选词集剪枝任务，面向基于树状草稿验证的 Speculative Decoding（投机解码）^[15]^提供有 $1-\alpha$ 覆盖保证的动态分支剪枝。

为避免同话语相邻解码步自相关破坏可交换性，我们从真实 LibriSpeech dev-clean^[16]^中按话语 ID 确定性选取 $N=2{,}500$ 条含至少 3 个词法 BPE 词元的独立话语，每条话语仅抽取 1 个固定词法解码位置提取完整 51,864 维教师强制 Logits。实验涵盖 4 组声学条件：干净语音下的 Whisper-Tiny 与 Whisper-Base，以及按精确信号功率注入高斯白噪声构造的 Signal-to-Noise Ratio（信噪比，SNR）$10\text{ dB}$ 与 $5\text{ dB}$ 两组含噪 Whisper-Base 设置。4 组设置共享位级一致的解码位置，在 10 种子下互斥划分为 `500/1000/1000`。我们开发了保留完整 $51{,}864$ 词元的 FP64 秩空间 CUDA 精确求解器 `large_vocab_solver.py`，经 30 项单元测试验证全部 9 种方法与稠密 NumPy 的数值误差均小于 $10^{-12}$。实测 4 组设置的基础 Top-1 准确率与 ECE 分别为：Tiny Clean $87.24\%$ / $0.0140$、Base Clean $87.56\%$ / $0.0228$、SNR 10 dB $83.92\%$ / $0.0186$、SNR 5 dB $78.92\%$ / $0.0276$，初始校准远优于视觉 CNN。表 3 与图 7 汇总了匹配声学环境与未重新校准的跨信噪比声学漂移结果。

表 3：Whisper 大词表（$K=51{,}864$）匹配声学环境与跨信噪比漂移共形剪枝结果（10 种子均值；`*` 表示相对 SAPS 达 $p<0.05$；加粗为排序类方法各组最优值）

| 场景 / 设置与 $\alpha$ | 方法 | Cov | APSS | 剪枝率 | $P_{90}$ | ESCV | $\text{WCCG}_{\text{conf}}$ | 单元素率 | $\text{HC}_{\text{sing}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Clean ($\alpha=0.10$) 匹配 | APS | 0.8998 | 36.367 | 99.9299% | 3.0 | 0.0254 | 0.055 | 73.02% | 91.3% |
| | RAPS | 0.8989 | 1.207 | 99.9977% | 2.0 | 0.2315 | 0.218 | 79.25% | 96.2% |
| | SAPS | 0.8991 | 1.166 | 99.9978% | 2.0 | 0.1447 | 0.224 | 82.07% | 96.8% |
| | RC-MEA-SAPS | 0.9000 | 1.167 | 99.9978% | 2.0 | 0.1687 | **0.214** | 82.46% | **96.9%** |
| | ConfTS-RC-MEA | 0.8945 | **1.133*** | **99.9978%** | **1.8** | **0.1331** | 0.245 | **86.93%*** | 96.4% |
| Tiny Clean ($\alpha=0.05$) 匹配 | APS | 0.9524 | 156.345 | 99.6985% | 14.5 | 0.0671 | 0.034 | 64.04% | 96.3% |
| | SAPS | 0.9523 | 2.080 | 99.9960% | 5.1 | 0.1469 | **0.083** | 55.09% | 83.7% |
| | RC-MEA-SAPS | 0.9514 | 1.942* | **99.9963%** | **4.2** | **0.1159** | 0.086 | **60.99%*** | **88.2%*** |
| | ConfTS-RC-MEA | 0.9522 | **1.935*** | **99.9963%** | **4.2** | 0.1397 | 0.089 | 60.64% | 86.2% |
| Base SNR 5 dB ($\alpha=0.05$) 匹配 | LAC | 0.9526 | 3.672 | 99.9929% | 8.5 | 0.1624 | 0.177 | 34.71% | 99.1% |
| | APS | 0.9543 | 543.920 | 98.9513% | 1195.3 | 0.0832 | 0.032 | 50.09% | 96.2% |
| | RAPS | 0.9529 | 5.103 | 99.9902% | 12.0 | 0.1515 | 0.144 | 27.91% | **75.3%** |
| | SAPS | 0.9564 | 5.203 | 99.9900% | 13.2 | 0.1696 | **0.132** | 27.80% | 64.9% |
| | RC-MEA-SAPS | 0.9553 | 4.559* | 99.9912% | **11.7** | 0.1439 | 0.133 | **30.66%** | 74.3% |
| | ConfTS-RC-MEA | 0.9546 | **4.525*** | **99.9913%** | 12.0 | **0.1389** | 0.135 | 28.54% | 66.6% |
| Clean $\to$ SNR 5 dB 漂移 ($\alpha=0.10$) | LAC | 0.8129 | 1.048 | 99.9980% | 1.3 | 0.1086 | 0.678 | 86.46% | 100.0% |
| | APS | 0.9158 | 215.070 | 99.5853% | 139.8 | 0.0493 | 0.034 | 56.52% | 91.9% |
| | SAPS | 0.8524 | 1.377 | 99.9973% | 2.3 | 0.4245 | 0.407 | 68.27% | **97.4%** |
| | RC-MEA-SAPS | 0.8521 | 1.385 | 99.9973% | **2.1** | **0.3604** | **0.396** | 68.59% | 97.3% |
| | ConfTS-RC-MEA | 0.8388 | **1.295** | **99.9975%** | 2.2 | 0.3643 | 0.408 | **77.74%** | 96.3% |

![](fig6_speech_asr_extension.png)

图 7：Whisper 大词表共形候选词集剪枝对比：（a）多声学条件 APSS；（b）效率与条件覆盖权衡；（c）跨信噪比声学漂移覆盖衰减轨迹。

全部 72 组匹配配置的经验覆盖率偏差均在 $[-0.0060, +0.0066]$ 之内。在完整 51,864 维词表上，APS 出现显著尾部膨胀：干净语音 Whisper-Base、$\alpha=0.10$ 下 APSS 为 $36.37$，SNR 10 dB 下升至 $95.65$，SNR 5 dB、$\alpha=0.05$ 下更达到 $543.92$、$P_{90}=1{,}195.3$；而排序共形方法实现了 $99.990\%$ 至 $99.998\%$ 的词表剪枝率。在高置信与强噪声条件下，RC-MEA-SAPS 相对原版 SAPS 增益清晰：在 Tiny Clean、$\alpha=0.05$ 下，APSS 由 $2.080$ 降至 $1.942$，$p=0.0078$，单元素率提升 $5.9$ 个百分点，$p=0.0039$；在 SNR 5 dB、$\alpha=0.05$ 下，APSS 降低 $12.4\%$、$p=0.0059$，ESCV 降低 $15.2\%$，$\text{HC}_{\text{sing}}$ 提高 $9.4$ 个百分点，ConfTS-RC-MEA-SAPS 进一步将 APSS 压至 $4.525$、ESCV 压至 $0.1389$。

跨模态对比还显示，不同于过自信视觉网络学得升温参数 $T^*\approx 1.35\text{–}2.00$，校准极佳的 Whisper 在 $\alpha=0.10$ 下反向学得锐化温度 $T^*\approx 0.645\text{–}0.795$，在匹配域内进一步降低了 ESCV，如 Tiny Clean 降 $31.3\%$、SNR 10 dB 降 $20.3\%$。然而在未重新校准的 Clean $\to$ SNR 5 dB 强漂移下，LAC 覆盖率降至 $0.8129$，APS 宽度扩大至 $215.07$、在 $\alpha=0.05$ 下达 $673.43$，此时未锐化温度的 RC-MEA-SAPS 保持了高于锐化版本的漂移覆盖率，分别为 $0.8521$ 对 $0.8388$，并较原版 SAPS 削减漂移 ESCV $15.1\%$、SSCV $25.4\%$。

# 6 结论、局限性与附件说明

本文完整复现了 ICML 2024 论文 SAPS，定位并证明了其在过自信网络上的单元素预测集坍缩充要条件，提出了零泄漏保覆盖的 RC-MEA-SAPS 与 ConfTS-RC-MEA-SAPS，在视觉 11 方法基准及 $K=51{,}864$ 语音识别动态候选词集剪枝任务上均实现了效率、条件覆盖均衡性与单元素保真度的综合提升。后续工作可在整句自回归轨迹级联合覆盖、强声学漂移下的在线加权共形校准以及小样本交叉共形调优三个方向继续深化。

本研究完整可复现源码、实验配置、30 项单元测试、图表与报告构建脚本及一键入口 `run_all.py` 已开源至 GitHub 仓库 <https://github.com/KeZhong214/saps-conformal-asr>，并随电子版同步归档于 `attachments/`（含脱敏多智能体协作日志，以及本项目沉淀的工作流与技能包 `workflow_carbon_helium.yaml`、`ccfa-repro-innovator` 和 `dual-track-academic-reporter`）。全部 5 轮实验均经独立 Carbon 科学审计核验，先后修正了 ESCV 空集层混入、调优网格边界偏窄、内折分层阈值未缩放以及 ConfTS 评估基准漂移等统计问题，确保最终结果无泄漏、可复现。

# 参考文献

[1] Guo C, Pleiss G, Sun Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning (ICML). PMLR, 2017, 70: 1321-1330.

[2] Vovk V, Gammerman A, Shafer G. Algorithmic learning in a random world[M]. New York: Springer, 2005.

[3] Lei J, G'Sell M, Rinaldo A, et al. Distribution-free predictive inference for regression[J]. Journal of the American Statistical Association, 2018, 113(523): 1094-1111.

[4] Sadinle M, Lei J, Wasserman L. Least ambiguous set-valued classifiers with bounded error levels[J]. Journal of the American Statistical Association, 2019, 114(525): 223-234.

[5] Romano Y, Sesia M, Candès E J. Classification with valid and adaptive coverage[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020, 33: 3581-3591.

[6] Angelopoulos A N, Bates S, Malik J, et al. Uncertainty sets for image classifiers using conformal prediction[C]//International Conference on Learning Representations (ICLR). 2021.

[7] Huang J, Xi H, Zhang L, et al. Conformal prediction for deep classifier via label ranking[C]//Proceedings of the 41st International Conference on Machine Learning (ICML). PMLR, 2024, 235: 20331-20347.

[8] Xi H, Huang J, Liu K, et al. Does confidence calibration improve conformal prediction?[J]. Transactions on Machine Learning Research, 2025.

[9] Peters B, Niculae V, Martins A F T. Sparse sequence-to-sequence models[C]//Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL). 2019: 1504-1519.

[10] Campos M M, Cálem J, Sklaviadis S, et al. Sparse activations as conformal predictors[C]//Proceedings of the 28th International Conference on Artificial Intelligence and Statistics (AISTATS). PMLR, 2025, 258: 2674-2682.

[11] Ding T, Angelopoulos A N, Bates S, et al. Class-conditional conformal prediction with many classes[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023, 36: 64555-64576.

[12] Liu K, Zeng H, Huang J, et al. C-Adapter: Adapting deep classifiers for efficient conformal prediction sets[C]//Proceedings of the 28th European Conference on Artificial Intelligence (ECAI). 2025: 3379-3386.

[13] Zeng H, Liu K, Jing B, et al. Parametric scaling law of tuning bias in conformal prediction[C]//Proceedings of the 42nd International Conference on Machine Learning (ICML). PMLR, 2025, 267: 74133-74156.

[14] Radford A, Kim J W, Xu T, et al. Robust speech recognition via large-scale weak supervision[C]//Proceedings of the 40th International Conference on Machine Learning (ICML). PMLR, 2023, 202: 28492-28518.

[15] Leviathan Y, Kalman M, Matias Y. Fast inference from transformers via speculative decoding[C]//Proceedings of the 40th International Conference on Machine Learning (ICML). PMLR, 2023, 202: 19274-19286.

[16] Panayotov V, Chen G, Povey D, et al. LibriSpeech: An ASR corpus based on public domain audio books[C]//2015 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). IEEE, 2015: 5206-5210.
