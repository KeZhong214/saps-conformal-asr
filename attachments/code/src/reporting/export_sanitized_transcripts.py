"""Sanitize and export multi-agent conversation transcripts for course submission attachments.

Reads the compact `transcript.jsonl` logs for:
- Main Orchestrator (`Gemini Carbon (High)`)
- Experimenter Subagent (`helium_experimenter` on `Gemini Helium (High)`)
- Scientific Auditor Subagent (`carbon_scientific_auditor` on `Gemini Carbon (High)`)

Replaces local OS user home directory strings (`C:\\Users\\<name>`, `C:/Users/<name>`,
URL-encoded equivalents) with `<USER_HOME>` and redacts any API-key/token patterns,
then writes sanitized JSONL files plus a clean Markdown summary (`agent_collaboration_record.md`).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


SECRET_PATTERNS = [
    (re.compile(r"(AIza[0-9A-Za-z_\-]{25,})"), "<REDACTED_API_KEY>"),
    (re.compile(r"(sk-[0-9A-Za-z_\-]{20,})"), "<REDACTED_API_KEY>"),
    (re.compile(r"(hf_[0-9A-Za-z]{20,})"), "<REDACTED_HF_TOKEN>"),
    (re.compile(r"(ghp_[0-9A-Za-z]{20,})"), "<REDACTED_GH_TOKEN>"),
]


def sanitize_text(text: str) -> str:
    # Replace local Windows user home path variants (1, 2, or 4+ backslashes, forward slashes, or URL-encoded)
    s = re.sub(r"[A-Za-z]:(?:[/\\])+Users(?:[/\\])+[^\\/\s\"'`]*", "<USER_HOME>", text)
    s = s.replace("%E5%91%A8%E8%88%AA%E5%8C%97", "<USER_NAME>")
    for pat, repl in SECRET_PATTERNS:
        s = pat.sub(repl, s)
    return s


def export_jsonl(src_path: Path, dst_path: Path) -> dict[str, Any]:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    lines_out: list[str] = []
    role_counts: dict[str, int] = {}
    tool_counts: dict[str, int] = {}
    excerpts: list[dict[str, str]] = []

    if not src_path.exists():
        return {"source": str(src_path), "exists": False, "lines": 0}

    raw_lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, line in enumerate(raw_lines):
        clean_line = sanitize_text(line)
        lines_out.append(clean_line)
        try:
            obj = json.loads(clean_line)
        except Exception:
            continue
        role = str(obj.get("role") or obj.get("type") or obj.get("author") or "entry")
        role_counts[role] = role_counts.get(role, 0) + 1
        tname = obj.get("tool") or obj.get("tool_name") or obj.get("name")
        if tname:
            tool_counts[str(tname)] = tool_counts.get(str(tname), 0) + 1
        # Collect compact human-readable turn summaries for user/assistant text
        content = obj.get("content") or obj.get("text") or obj.get("message")
        if isinstance(content, str) and len(content.strip()) > 0 and role.lower() in ("user", "assistant", "model"):
            snippet = re.sub(r"\s+", " ", content.strip())[:240]
            if len(excerpts) < 40:
                excerpts.append({"line": str(idx + 1), "role": role, "snippet": snippet})

    dst_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return {
        "source_name": src_path.name,
        "output_file": dst_path.name,
        "exists": True,
        "lines": len(lines_out),
        "role_counts": role_counts,
        "top_tools": sorted(tool_counts.items(), key=lambda kv: -kv[1])[:12],
        "excerpts": excerpts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sanitize and export multi-agent conversation logs.")
    parser.add_argument("--brain-dir", type=Path, required=True)
    parser.add_argument("--main-id", type=str, required=True)
    parser.add_argument("--helium-id", type=str, required=True)
    parser.add_argument("--auditor-id", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    sessions = [
        ("main_carbon_orchestrator", "Main Orchestrator (Gemini Carbon High)", args.main_id),
        ("subagent_helium_experimenter", "Experimenter Subagent (Gemini Helium High)", args.helium_id),
        ("subagent_carbon_auditor", "Scientific Auditor Subagent (Gemini Carbon High)", args.auditor_id),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for slug, label, cid in sessions:
        src = args.brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        dst = args.out_dir / f"{slug}_sanitized.jsonl"
        info = export_jsonl(src, dst)
        info["label"] = label
        info["conversation_id"] = cid
        summaries.append(info)

    md_lines = [
        "# 多智能体协作完整对话记录与脱敏归档说明",
        "",
        "本目录包含《机器学习》课程期末项目全流程的多智能体交互记录（已对本地操作系统用户目录路径及潜在密钥特征执行自动化脱敏处理，将本地主目录统一替换为 `<USER_HOME>`）。",
        "",
        "## 一、协作角色与归档文件索引",
        "",
        "| 角色与模型 | 会话标识（Conversation ID） | 脱敏日志文件 | 记录行数 |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| {s['label']} | `{s['conversation_id']}` | `{s.get('output_file', 'N/A')}` | {s.get('lines', 0)} |"
        )

    md_lines.extend(
        [
            "",
            "## 二、Carbon–Helium 闭环迭代里程碑摘要",
            "",
            "1. **选题调研与方案确认（Main Carbon High）**：检索近 5 年 CCF-A 机器学习顶会论文，确定 ICML 2024 论文 *Conformal Prediction for Deep Classifier via Label Ranking*（SAPS）为复现与改进对象，并经用户确认采用方案 A 与双轨报告要求。",
            "2. **Round 01 核心复现与首次审计修复（Helium High -> Carbon Auditor）**：完成 8 个预训练视觉骨干网络（CIFAR-100 / CIFAR-10 各 4 个）的 `LAC`、`APS`、`RAPS`、`SAPS` 10 种子无泄漏复现。Carbon 审计发现 `ESCV` 统计包含空集（$j=0$）导致 CIFAR-10 指标饱和为 `0.9000`（编号 `[B1]`），随即下发补丁任务书在 Round 01.1 中修正为遵循原论文第 4.1 节的非空分层定义并单独汇报 `Empty Rate`。",
            r"3. **Round 02–03 局限性诊断与初始改进审计（Helium High -> Carbon Auditor）**：发现高过自信模型上的 `Singleton Collapse` 现象（$\hat{q}_{1-\alpha} > 1 + \lambda$），实现 `MEA-SAPS` 与温度/图像失真压力测试。Carbon 审计拦截三项隐患：`[B1]` `SAPS` 与 `MEA-SAPS` 的 $\lambda$ 网格上界不对称、`[B2]` 内层验证集 `min_stratum_size=30` 未按样本量比例缩放导致高层统计饥饿、`[B3]` 坍缩判据未纳入最大熵调制上界 $\phi_\gamma^{\max}$，并在 Round 03 全部清零通过。",
            r"4. **Round 04 深度文献调研与多路线融合对决（Carbon Deep Research -> Helium High -> Carbon Auditor）**：调研 2024–2026 年顶会后续工作（`ConfTS` [TMLR 2025]、`C-Adapter` [ECAI 2025]、`1.5-Entmax` [AISTATS 2025]、`Clustered-CP` [NeurIPS 2023]、调参偏差理论 [ICML 2025]），提出自研反坍缩得分 `RC-MEA-SAPS` 及协同融合方案 `ConfTS-RC-MEA-SAPS`。Carbon 审计识别并修复 `[B1]` 移动标尺问题（禁止用温度缩放后的概率划分高置信子集掩码），确保全部 11 种方法在同一原始置信度基准上公平评估。",
            r"5. **Round 05 语音识别跨领域拓展（Carbon Task Book -> Helium High -> Carbon Auditor）**：根据用户反馈移除表格模型实验，转向 `Whisper` 自动语音识别超大词表（$K=51{,}864$）解码步共形候选集与动态投机解码树剪枝实验，在 `LibriSpeech dev-clean` 2,500 条独立语音（Clean / SNR 10 dB / SNR 5 dB）上实现零截断 GPU 排序空间精确求解与跨信噪比漂移评测。",
            r"6. **双轨报告撰写、自动化质检与 Carbon 终审**：生成含原生 Word OMML 公式的完整电子版报告（`.docx` / `.pdf` / `.md`）与严格控制正文 $\le 10$ 页的纸质精简版报告（`.pdf` / `.docx`），通过去 AI 味、零比喻检查及逐页视觉审核。",
            "",
            "## 三、各会话脱敏摘要统计",
            "",
        ]
    )

    for s in summaries:
        md_lines.append(f"### {s['label']}")
        md_lines.append(f"- 脱敏文件：`{s.get('output_file', 'N/A')}`（共 `{s.get('lines', 0)}` 条 JSONL 记录）")
        if s.get("role_counts"):
            rc_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(s["role_counts"].items()))
            md_lines.append(f"- 记录分布：{rc_str}")
        if s.get("top_tools"):
            tt_str = ", ".join(f"`{k}` ({v})" for k, v in s["top_tools"])
            md_lines.append(f"- 主要工具调用：{tt_str}")
        md_lines.append("")

    record_path = args.out_dir / "agent_collaboration_record.md"
    record_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Verify zero local OS path leaks across all output files
    leaks = []
    for p in args.out_dir.glob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if re.search(r"[A-Za-z]:(?:[/\\])+Users(?:[/\\])+", txt):
                leaks.append(p.name)

    report = {"status": "PASS" if not leaks else "FAIL", "leaks": leaks, "files": [p.name for p in args.out_dir.glob("*")]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not leaks else 1


if __name__ == "__main__":
    raise SystemExit(main())
