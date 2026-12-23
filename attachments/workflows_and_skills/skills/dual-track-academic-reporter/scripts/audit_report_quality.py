#!/usr/bin/env python3
"""Automated quality, prose style, citation, and <=10-body-page PDF audit gate."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BANNED_AI_PHRASES = [
    "值得注意的是",
    "不言而喻",
    "总而言之",
    "显而易见",
    "赋能",
    "抓手",
    "双刃剑",
    "划时代",
    "里程碑式",
    "前所未有",
    "就像",
    "好比",
    "仿佛一位",
    "厨师",
    "流水线工人",
    "裁判",
    "Excess Size-Stratified",
    "超额规模",
]


def check_md_citations(md_text: str, label: str) -> list[str]:
    issues: list[str] = []
    parts = re.split(r"^#\s*参考文献\s*$", md_text, maxsplit=1, flags=re.MULTILINE)
    body = parts[0]
    refs_section = parts[1] if len(parts) > 1 else ""
    ref_nums = [int(m) for m in re.findall(r"^\[(\d+)\]\s+", refs_section, flags=re.MULTILINE)]
    expected_refs = list(range(1, len(ref_nums) + 1))
    if not ref_nums or ref_nums != expected_refs:
        issues.append(f"{label}: reference list numbering invalid ({ref_nums})")
        return issues

    seen: list[int] = []
    for match in re.finditer(r"\^\[([0-9,\-\s]+)\]\^", body):
        raw = match.group(1)
        for token in raw.split(","):
            token = token.strip()
            if "-" in token:
                a, b = token.split("-", 1)
                nums = list(range(int(a), int(b) + 1))
            else:
                nums = [int(token)]
            for n in nums:
                if n < 1 or n > len(ref_nums):
                    issues.append(f"{label}: citation [{n}] out of range 1..{len(ref_nums)}")
                elif n not in seen:
                    seen.append(n)
    if seen != expected_refs:
        issues.append(f"{label}: citations not in strict sequential first-appearance order: {seen} != {expected_refs}")
    return issues


def scan_prose(text: str, label: str) -> list[dict[str, object]]:
    hits = []
    lines = text.splitlines()
    for idx, line in enumerate(lines, start=1):
        for phrase in BANNED_AI_PHRASES:
            if phrase in line:
                hits.append({"file": label, "line": idx, "phrase": phrase, "snippet": line.strip()[:120]})
    return hits


def check_bib(bib_path: Path) -> list[str]:
    issues = []
    if not bib_path.exists():
        return [f"Missing bibliography file: {bib_path}"]
    content = bib_path.read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\{([^,]+),", content)
    if len(entries) < 8:
        issues.append(f"Expected >= 8 verified references in {bib_path.name}, found {len(entries)}")
    if "TODO" in content or "FIXME" in content:
        issues.append(f"Placeholder marker found in {bib_path.name}")
    return issues


def check_pdf_pages(pdf_path: Path, max_body_pages: int, has_cover: bool) -> dict[str, object]:
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    body_pages = total_pages - 1 if has_cover else total_pages
    doc.close()
    return {
        "pdf": str(pdf_path),
        "total_pages": total_pages,
        "body_pages_excluding_cover": body_pages,
        "max_body_pages": max_body_pages,
        "pass": 1 <= body_pages <= max_body_pages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit dual-track academic reports.")
    parser.add_argument("--full-md", type=Path, required=True)
    parser.add_argument("--print-tex", type=Path, default=None)
    parser.add_argument("--print-pdf", type=Path, required=True)
    parser.add_argument("--bib", type=Path, required=True)
    parser.add_argument("--max-body-pages", type=int, default=10)
    parser.add_argument("--cover-pages", type=int, default=1)
    args = parser.parse_args()

    errors: list[str] = []
    prose_hits: list[dict[str, object]] = []

    if args.full_md.exists():
        full_text = args.full_md.read_text(encoding="utf-8")
        prose_hits.extend(scan_prose(full_text, args.full_md.name))
        errors.extend(check_md_citations(full_text, args.full_md.name))
    else:
        errors.append(f"Missing full report markdown: {args.full_md}")

    if args.print_tex and args.print_tex.exists():
        prose_hits.extend(scan_prose(args.print_tex.read_text(encoding="utf-8"), args.print_tex.name))
        print_md = args.print_tex.with_suffix(".md")
        if print_md.exists():
            pm_text = print_md.read_text(encoding="utf-8")
            prose_hits.extend(scan_prose(pm_text, print_md.name))
            errors.extend(check_md_citations(pm_text, print_md.name))

    if prose_hits:
        errors.append(f"Banned metaphor/AI-cliche hits found: {len(prose_hits)}")

    bib_issues = check_bib(args.bib)
    errors.extend(bib_issues)

    pdf_check = {}
    if args.print_pdf.exists():
        pdf_check = check_pdf_pages(args.print_pdf, args.max_body_pages, has_cover=(args.cover_pages > 0))
        if not pdf_check["pass"]:
            errors.append(
                f"Print PDF body page count {pdf_check['body_pages_excluding_cover']} exceeds limit {args.max_body_pages}"
            )
    else:
        errors.append(f"Missing print PDF: {args.print_pdf}")

    out = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "prose_hits": prose_hits,
        "pdf_check": pdf_check,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
