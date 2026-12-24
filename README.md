# 基于标签排序的深度分类器共形预测研究 —— SAPS 算法复现、改进与语音识别拓展

- **GitHub 开源仓库**：<https://github.com/KeZhong214/saps-conformal-asr>
- **课程名称**：《机器学习》课程期末研究报告
- **学生姓名**：周航北（学号：`2026286560251`）
- **所属学院**：前沿交叉学科研究院
- **任课教师**：袁成
- **核心复现论文（CCF-A）**：Jianguo Huang, Huajun Xi, Linjun Zhang, Huaxiu Yao, Yue Qiu, Hongxin Wei. *Conformal Prediction for Deep Classifier via Label Ranking* (**SAPS**), **ICML 2024**, PMLR 235: 20331–20347.

---

## 一、项目亮点概览

1. **理论与视觉复现（Rounds 01–02）**：完整证明划分共形预测有限样本双向覆盖定理并复现 `CIFAR-100` / `CIFAR-10` 四类异构视觉主干（`ResNet-56`、`VGG-16-BN`、`RepVGG-A2`、`MobileNetV2`）10 种子零泄漏基准与温度缩放、三类图像失真偏移压力测试。
2. **结构性缺陷诊断与算法改进（Rounds 03–04）**：定位并证明原版 SAPS 在高过自信网络上的 **Singleton Collapse（单元素预测集坍缩）** 充要条件 $\hat{q}_{1-\alpha} > 1 + \lambda$，提出严格保覆盖的 `RC-MEA-SAPS` 及温度协同方案 `ConfTS-RC-MEA-SAPS`，在 11 方法基准（含 `ConfTS-SAPS`、`Entmax-SAPS`、`Clustered-SAPS`）中于 $\alpha=0.05$ 下取得全场最低平均预测集规模 `5.621`，并将高置信度单元素率恢复至原版的 `4.45` 倍。
3. **跨领域大词表语音识别拓展（Round 05）**：将排序共形方法拓展至 `LibriSpeech dev-clean`（$N=2{,}500$ 条独立话语）与预训练 `Whisper` 模型（$K=51{,}864$ 维 BPE 词表）的候选词集动态剪枝任务，研发零截断 FP64 秩空间 GPU 精确求解器（`src/conformal/large_vocab_solver.py`），与稠密 NumPy 数值误差 $< 10^{-12}$，实现 `99.990%–99.998%` 词表剪枝率并揭示跨模态温度缩放方向分异及跨信噪比声学漂移规律。

---

## 二、仓库目录结构

```text
saps-conformal-asr/
├── run_all.py                     # 一键验证 (--mode verify) 与全流程复现 (--mode full) 入口
├── REPRODUCIBILITY.md             # 详细环境配置与复现说明
├── requirements.txt               # Python 依赖清单
├── pytest.ini                     # Pytest 配置
├── configs/                       # 实验超参数网格与 Carbon–Helium 迭代工作流配置
├── src/
│   ├── conformal/                 # 共形得分函数、校准器、高级方法与 K=51,864 GPU 精确求解器
│   ├── data/                      # CIFAR-100/10 与 LibriSpeech + Whisper 数据与 Logits 提取器
│   ├── evaluation/                # 统一指标（Coverage/APSS/ESCV/SSCV/WCCG/HC_sing）与检验
│   ├── experiments/               # Rounds 01–05 完整实验驱动脚本
│   ├── visualization/             # 出版级 300 DPI PNG 与矢量 PDF 绘图脚本（fig1–fig7）
│   └── reporting/                 # 原生 Word OMML 构建器与脱敏对话记录导出器
├── tests/                         # 30 项自动化单元测试（全通过，<1e-12 数值一致性）
├── results/
│   ├── tables/                    # 全部汇总 CSV 实验数据表（零 NaN/Inf）
│   ├── raw_runs/                  # 逐种子原始运行记录与核验 JSON
│   └── figures/                   # fig1–fig7 双格式插图（300 DPI PNG + 矢量 PDF）
├── reports/
│   ├── full_electronic/           # 完整电子版报告（Word / PDF / LaTeX / Markdown / BibTeX）
│   └── print_10pages/             # 10 页纸质精简版报告（PDF / Word / LaTeX / Markdown / BibTeX）
├── task_books/                    # Rounds 01–05 Carbon–Helium 迭代任务书与反馈 JSON
├── docs/                          # 2024–2026 前沿文献调研报告
├── .agents/skills/                # 自动化统计门控与双轨报告质量审计脚本
└── attachments/                   # 课程提交附件归档（code / agent_transcripts / workflows_and_skills）
```

> **关于 `data/` 缓存目录**：本地原始数据集、预训练视觉权重、`Whisper` 权重与提取后的 `.npz` Logits（合计约 2.1 GB）已通过 `.gitignore` 排除，运行 `python run_all.py --mode full` 时将由 `src/data/` 自动下载并重建。

---

## 三、双轨最终报告索引

### 1. 完整电子版报告（`reports/full_electronic/`）
- **Word 可编辑版（747 个原生 OMML 公式、7 张 300 DPI 插图、12 张三线表、首行两字符缩进与 GB/T 7714 上角标引用）**：
  `reports/full_electronic/机器学习期末报告_完整电子版_周航北_2026286560251.docx`
- **XeLaTeX 出版级 PDF（20 页：1 页独立封面 + 19 页目录/正文/参考文献/附录，零溢出）**：
  `reports/full_electronic/机器学习期末报告_完整电子版_周航北_2026286560251.pdf`
- **源文件与核验文献库**：`report_full.md`、`report_full.tex`、`references.bib`（16 篇逐篇核验正式发表文献）

### 2. 纸质精简版报告（`reports/print_10pages/`，严格 $\le 10$ 页正文）
- **XeLaTeX 随堂打印 PDF（1 页独立无页码封面 + 10 页正文与参考文献，共 11 页，零溢出）**：
  `reports/print_10pages/机器学习期末报告_纸质精简版_周航北_2026286560251.pdf`
- **配套精简 Word 版（351 个原生 OMML 公式、7 张插图、6 张三线表）**：
  `reports/print_10pages/机器学习期末报告_纸质精简版_周航北_2026286560251.docx`
- **源文件**：`report_print_10p.tex`、`report_print_10p.md`、`references.bib`

---

## 四、快速核验与全流程复现

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/KeZhong214/saps-conformal-asr.git
cd saps-conformal-asr
pip install -r requirements.txt

# 2. 快速核验模式（约 15 秒：30 项单元测试 + 实验零 NaN 门控 + 双轨报告引用与 <=10 页门控）
python run_all.py --mode verify

# 3. 完整复现模式（自动下载数据与权重，重跑 Rounds 01–05、重绘全部图表并执行全部门控）
python run_all.py --mode full
```
