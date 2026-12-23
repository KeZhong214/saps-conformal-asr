# 完整代码复现指南（REPRODUCIBILITY）

本项目为《机器学习》课程期末研究报告（*Conformal Prediction for Deep Classifier via Label Ranking*, SAPS, ICML 2024）的完整开源可复现代码、实验配置、任务书、工作流技能包与双轨报告仓库。

- **GitHub 开源仓库**：<https://github.com/KeZhong214/saps-conformal-asr>

## 1. 目录结构

- `src/conformal/`：核心共形预测得分与校准实现（`scores.py`、`predictor.py`、`advanced_methods.py`、`large_vocab_solver.py`），涵盖 `LAC`、`APS`、`RAPS`、`SAPS`、`MEA-SAPS`、`RC-SAPS`、`RC-MEA-SAPS`、`ConfTS-SAPS`、`ConfTS-RC-MEA-SAPS`、`Entmax-SAPS`、`Clustered-SAPS` 及 $K=51{,}864$ 零截断 FP64 GPU 精确求解器。
- `src/data/`：`CIFAR-100/10` 视觉主干网络 Logits 提取（`ResNet-56`、`VGG-16-BN`、`RepVGG-A2`、`MobileNetV2`）与 `LibriSpeech dev-clean` + `Whisper`（`openai/whisper-tiny.en`、`openai/whisper-base.en`）声学噪声注入和话语级单解码步 Logits 提取（运行 `--mode full` 时会自动下载缓存至 `data/` 目录）。
- `src/evaluation/`：统一评价指标模块（`metrics.py`：`Coverage`、`APSS`、`ESCV`、`SSCV`、`WCCG_class`、`WCCG_conf`、`Empty Rate`、`HC_sing`）与配对 Wilcoxon 符号秩检验。
- `src/experiments/`：Rounds 01–05 全部实验入口脚本。
- `src/visualization/`：出版级 300 DPI PNG 与矢量 PDF 图表生成脚本（`fig1`–`fig7`）。
- `src/reporting/`：原生 Word OMML `.docx` 构建工具（`build_docx_reports.py`）与脱敏对话记录导出器（`export_sanitized_transcripts.py`）。
- `configs/`：统一随机种子（Seed 42–51）、划分比例与网格参数配置（`experiment_config.yaml`）及 Carbon–Helium 工作流定义（`workflow_carbon_helium.yaml`）。
- `tests/`：30 项单元测试（包含有限样本覆盖率定理校验、无数据泄漏划分校验、$K=51{,}864$ CUDA 求解器与稠密 NumPy 的 $<10^{-12}$ 数值一致性校验等）。
- `task_books/`：Rounds 01–05 Carbon–Helium 迭代任务书与实验反馈 JSON 记录。
- `results/`：全部汇总数据表（`results/tables/`）与出版级图表（`results/figures/`）。
- `reports/`：完整电子版（Word/PDF/LaTeX/Markdown）与 10 页纸质精简版（PDF/Word/LaTeX/Markdown）。
- `run_all.py`：一键验证与全流程复现命令行入口（同时备份于 `attachments/code/run_all.py`）。

## 2. 运行环境要求

- Python $\ge 3.10$（本实验实测环境：Python 3.14.4，PyTorch 2.11.0+cu128，NVIDIA RTX 5070 Laptop GPU）。
- 克隆仓库并安装依赖：
  ```bash
  git clone https://github.com/KeZhong214/saps-conformal-asr.git
  cd saps-conformal-asr
  python -m venv .venv
  # Windows PowerShell:
  .\.venv\Scripts\pip.exe install -r requirements.txt
  # Linux / macOS:
  # .venv/bin/pip install -r requirements.txt
  ```

## 3. 快速验证与全流程复现命令

在仓库根目录下运行：

1. **一键运行全部 30 项单元测试与统计/报告门控验证（约 15 秒，无需 GPU 与数据下载）**：
   ```bash
   python run_all.py --mode verify
   ```
2. **完整重跑全部 5 轮实验（自动下载 CIFAR-100/10、预训练视觉主干、LibriSpeech dev-clean 与 Whisper 权重至 `data/`）、重绘全部 7 张图表并执行全套门控**：
   ```bash
   python run_all.py --mode full
   ```
3. **单独运行单元测试**：
   ```bash
   pytest -q
   ```

## 4. 关键统计纪律保证

- **严格零泄漏划分**：全部视觉（`1000/4000/5000`）与语音（`500/1000/1000`）实验均在 10 组互斥随机划分下运行，所有超参数 $(\lambda, \kappa, \beta, \gamma, T^*)$ 与参考统计量 $(R_{\text{ref}}, \mu_H, \sigma_H)$ 均严格在独立 $\mathcal{D}_{\text{tune}}$ 内折拟合后冻结，绝不触碰 $\mathcal{D}_{\text{cal}}$ 与 $\mathcal{D}_{\text{test}}$。
- **固定评估参考系**：所有方法（含 `ConfTS` 温度缩放系列）的 $\text{WCCG}_{\text{conf}}$ 分桶与 $\text{HC}_{\text{sing}}$ 高置信度掩码均严格基于未经缩放的原始 $T = 1.0$ 首位概率 $\hat{\pi}_{(1)}^{\text{raw}}$ 界定，杜绝评估标尺漂移。
- **话语级严格可交换性**：语音识别实验每条独立话语仅抽取严格 1 个确定性词法解码位置，杜绝同话语帧间自相关导致的虚假覆盖率。
