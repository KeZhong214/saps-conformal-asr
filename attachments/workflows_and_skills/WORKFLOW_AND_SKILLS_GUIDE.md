# 本项目专属多智能体工作流与自定义技能说明

本目录归档了在《机器学习》课程期末研究项目中沉淀形成的专属自动化科研工作流（`workflow_carbon_helium.yaml`）与两套可复用技能包（`skills/ccfa-repro-innovator/`、`skills/dual-track-academic-reporter/`）。

## 1. Carbon–Helium 多智能体迭代闭环架构

本项目严格遵循“主控规划（`Gemini Carbon (High)`）$\to$ 实验执行（`Gemini Helium (High)`）$\to$ 独立科学审计（`Gemini Carbon (High)`）$\to$ 缺陷返工”的闭环质量门控机制。

```mermaid
flowchart LR
    U["用户需求与关键节点确认"] --> C1["Main Carbon Orchestrator\n选题调研 / 文献综述 / 任务书制定"]
    C1 -->|"下发 JSON 任务书\n(task_round_0X.json)"| H["Helium Experimenter\n代码实现 / GPU 实验 / 单元测试 / 绘图"]
    H -->|"回传结构化结果\n(feedback_round_0X.json + CSV + 图表)"| A["Carbon Scientific Auditor\n独立源码审查 / 零泄漏核查 / 视觉 QA"]
    A -->|"存在 [B*] 阻塞缺陷\n下发补丁任务书"| H
    A -->|"Verdict: PASS\n(0 阻塞项)"| C2["进入下一研究轮次或双轨报告撰写"]
    C2 --> R["Dual-Track Academic Reporter\n完整电子版 (.docx/.pdf) + <=10 页纸质版"]
```

## 2. 文件清单与技能职责

1. **`workflow_carbon_helium.yaml`**：形式化定义了从选题调研、5 轮递进实验（主复现、压力测试、缺陷诊断与消融、前沿调研与 11 方法基准、语音识别超大词表拓展）到双轨报告构建与附件脱敏打包的阶段契约、输入输出产物及硬性准出门控。
2. **`skills/ccfa-repro-innovator/`（CCF-A 论文复现与算法创新执行技能）**：
   - `SKILL.md`：规定零数据泄漏三分割协议、10 种子统计检验规范、图表可读性与配色标准，以及与独立审计代理的交互格式。
   - `scripts/verify_experiment_gate.py`：自动化实验数据门控脚本，校验全部 CSV 表存在性、零 `NaN/Inf`、边际覆盖率理论下界与图表完整度。
3. **`skills/dual-track-academic-reporter/`（双轨学术报告撰写与质检技能）**：
   - `SKILL.md`：规定完整电子版（Word 原生 OMML 公式 + XeLaTeX PDF）与严格 $\le 10$ 页纸质精简版的双轨同步撰写流程、术语首现格式 `英文原术语（中文释义）`、零随意比喻约束及逐页视觉审查流程。
   - `scripts/audit_report_quality.py`：自动化报告质量门控脚本，扫描禁用 AI 套话与生活化比喻、核验 BibTeX 文献库条目数与占位符，并调用 PyMuPDF 严格断言纸质版正文页数（不含独立封面）$\le 10$ 页。

## 3. 五轮迭代审计真实拦截记录（Rounds 01–05）

| 轮次 | 阶段目标 | Carbon 独立审计发现并拦截的真实隐患 | 修正落地与复审结论 |
| :---: | :--- | :--- | :--- |
| Round 01 | 视觉四模型主复现 | 初版 `ESCV` 未排除空集层 $j=0$，导致空集 0% 覆盖率扭曲指标 | 严格按 ICML 2024 定义仅统计非空精确规模层 $j \ge 1$ 并单列 `Empty Rate`；复审 `PASS` |
| Round 02 | 温度与失真压力测试 | 原版 SAPS 初始 $\lambda$ 网格偏窄，高温下存在边界截断风险 | 统一扩展为 12 点对称对数网格 $\lambda \in [0.002, 0.50]$；复审 `PASS` |
| Round 03 | 坍缩诊断与消融 | 内折 50/50 划分样本减半，固定最小分层阈值易致内折 ESCV 退化；坍缩判据漏计 $\phi_\gamma^{\max}$ | 按样本比例缩放内折最小分层阈值并加入尾层合并回退；补全严格坍缩阈值判据；复审 `PASS` |
| Round 04 | 11 方法全景基准 | `ConfTS` 改变测试集 $\hat{\pi}_{(1)}$，若用缩放后概率划分评估子集将导致跨方法标尺漂移 | 强制全部 11 种方法统一在原始 $T=1.0$ 概率 $\hat{\pi}_{(1)}^{\text{raw}}$ 上计算 $\text{WCCG}_{\text{conf}}$ 与 $\text{HC}_{\text{sing}}$；复审 `PASS` |
| Round 05 | Whisper ASR ($K=51{,}864$) 拓展 | 核查话语级独立可交换性、无 Top-$M$ 截断精确求解与 FP64 数值误差 | 每条话语仅抽 1 个确定词法解码位；CUDA 秩空间求解器与稠密 NumPy 误差 $<10^{-12}$；30/30 测试全通，`0` 阻塞项 `PASS` |
