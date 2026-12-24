# 多智能体协作完整对话记录与脱敏归档说明

本目录包含《机器学习》课程期末项目全流程的多智能体交互记录（已对本地操作系统用户目录路径及潜在密钥特征执行自动化脱敏处理，将本地主目录统一替换为 `<USER_HOME>`）。

## 一、协作角色与归档文件索引

| 角色与模型 | 会话标识（Conversation ID） | 脱敏日志文件 | 记录行数 |
| :--- | :--- | :--- | :---: |
| Main Orchestrator (Gemini Carbon High) | `c8de1252-60c1-429b-870f-7afcd8a78acb` | `main_carbon_orchestrator_sanitized.jsonl` | 910 |
| Experimenter Subagent (Gemini Helium High) | `943b93e3-e1eb-487e-bc17-7f9ffdef8d91` | `subagent_helium_experimenter_sanitized.jsonl` | 368 |
| Scientific Auditor Subagent (Gemini Carbon High) | `549959ef-e870-459b-b1ea-557fab34f5a1` | `subagent_carbon_auditor_sanitized.jsonl` | 245 |

## 二、Carbon–Helium 闭环迭代里程碑摘要

1. **选题调研与方案确认（Main Carbon High）**：检索近 5 年 CCF-A 机器学习顶会论文，确定 ICML 2024 论文 *Conformal Prediction for Deep Classifier via Label Ranking*（SAPS）为复现与改进对象，并经用户确认采用方案 A 与双轨报告要求。
2. **Round 01 核心复现与首次审计修复（Helium High -> Carbon Auditor）**：完成 8 个预训练视觉骨干网络（CIFAR-100 / CIFAR-10 各 4 个）的 `LAC`、`APS`、`RAPS`、`SAPS` 10 种子无泄漏复现。Carbon 审计发现 `ESCV` 统计包含空集（$j=0$）导致 CIFAR-10 指标饱和为 `0.9000`（编号 `[B1]`），随即下发补丁任务书在 Round 01.1 中修正为遵循原论文第 4.1 节的非空分层定义并单独汇报 `Empty Rate`。
3. **Round 02–03 局限性诊断与初始改进审计（Helium High -> Carbon Auditor）**：发现高过自信模型上的 `Singleton Collapse` 现象（$\hat{q}_{1-\alpha} > 1 + \lambda$），实现 `MEA-SAPS` 与温度/图像失真压力测试。Carbon 审计拦截三项隐患：`[B1]` `SAPS` 与 `MEA-SAPS` 的 $\lambda$ 网格上界不对称、`[B2]` 内层验证集 `min_stratum_size=30` 未按样本量比例缩放导致高层统计饥饿、`[B3]` 坍缩判据未纳入最大熵调制上界 $\phi_\gamma^{\max}$，并在 Round 03 全部清零通过。
4. **Round 04 深度文献调研与多路线融合对决（Carbon Deep Research -> Helium High -> Carbon Auditor）**：调研 2024–2026 年顶会后续工作（`ConfTS` [TMLR 2025]、`C-Adapter` [ECAI 2025]、`1.5-Entmax` [AISTATS 2025]、`Clustered-CP` [NeurIPS 2023]、调参偏差理论 [ICML 2025]），提出自研反坍缩得分 `RC-MEA-SAPS` 及协同融合方案 `ConfTS-RC-MEA-SAPS`。Carbon 审计识别并修复 `[B1]` 移动标尺问题（禁止用温度缩放后的概率划分高置信子集掩码），确保全部 11 种方法在同一原始置信度基准上公平评估。
5. **Round 05 语音识别跨领域拓展（Carbon Task Book -> Helium High -> Carbon Auditor）**：根据用户反馈移除表格模型实验，转向 `Whisper` 自动语音识别超大词表（$K=51{,}864$）解码步共形候选集与动态投机解码树剪枝实验，在 `LibriSpeech dev-clean` 2,500 条独立语音（Clean / SNR 10 dB / SNR 5 dB）上实现零截断 GPU 排序空间精确求解与跨信噪比漂移评测。
6. **双轨报告撰写、自动化质检与 Carbon 终审**：生成含原生 Word OMML 公式的完整电子版报告（`.docx` / `.pdf` / `.md`）与严格控制正文 $\le 10$ 页的纸质精简版报告（`.pdf` / `.docx`），通过去 AI 味、零比喻检查及逐页视觉审核。

## 三、各会话脱敏摘要统计

### Main Orchestrator (Gemini Carbon High)
- 脱敏文件：`main_carbon_orchestrator_sanitized.jsonl`（共 `910` 条 JSONL 记录）
- 记录分布：`CHECKPOINT`: 4, `ERROR_MESSAGE`: 5, `GENERIC`: 604, `PLANNER_RESPONSE`: 225, `SYSTEM_MESSAGE`: 63, `USER_INPUT`: 9

### Experimenter Subagent (Gemini Helium High)
- 脱敏文件：`subagent_helium_experimenter_sanitized.jsonl`（共 `368` 条 JSONL 记录）
- 记录分布：`GENERIC`: 168, `PLANNER_RESPONSE`: 154, `SYSTEM_MESSAGE`: 46

### Scientific Auditor Subagent (Gemini Carbon High)
- 脱敏文件：`subagent_carbon_auditor_sanitized.jsonl`（共 `245` 条 JSONL 记录）
- 记录分布：`CHECKPOINT`: 3, `GENERIC`: 170, `PLANNER_RESPONSE`: 64, `SYSTEM_MESSAGE`: 8
