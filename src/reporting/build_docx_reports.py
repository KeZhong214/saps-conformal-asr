"""Build publication-grade Microsoft Word (.docx) reports with native OMML equations.

Pipeline:
1. Convert clean Markdown (with standard TeX $...$ / $$...$$ math and relative PNG paths)
   via `pypandoc` (Pandoc 3.9 bundled in `pypandoc_binary`), which compiles TeX math
   natively into editable Microsoft Word OMML (`m:oMath` / `m:oMathPara`).
2. Post-process with `python-docx`:
   - Configure page margins (A4), Chinese/English fonts (SimSun / SimHei / Times New Roman),
     line spacing, and running headers / page numbers (starting at 1 on body page 1).
   - Prepend a standalone formatted academic cover page (`周航北 / 2026286560251`,
     underlined fill-in lines for `学院` and `任课教师`, `2026 年 12 月`, followed by a
     section break so page numbering begins cleanly at Page 1 on the first body page).
   - Style all tables as clean academic three-line tables (1.5pt top/bottom rules,
     0.75pt header-separator rule, zero vertical borders, crisp cell padding).
   - Normalize figure widths and center alignment for embedded 300 DPI PNGs.
3. Run structural assertions: verify native OMML equation count, image count, table count,
   and zero unrendered `$$` or raw LaTeX delimiters in body text.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pypandoc
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


def _set_run_font(
    run,
    east_asia: str = "宋体",
    ascii_font: str = "Times New Roman",
    size_pt: float | None = None,
    bold: bool | None = None,
    color_rgb: tuple[int, int, int] | None = None,
) -> None:
    run.font.name = ascii_font
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:cs"), ascii_font)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def _clear_paragraph_indent(paragraph) -> None:
    paragraph.paragraph_format.left_indent = Pt(0)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    ppr = paragraph._p.get_or_add_pPr()
    ind = ppr.find(qn("w:ind"))
    if ind is not None:
        for attr in ("firstLineChars", "firstLine", "hanging", "hangingChars", "left", "leftChars"):
            ind.attrib.pop(qn(f"w:{attr}"), None)


def _set_first_line_indent_2chars(paragraph, body_pt: float) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    ind = ppr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        ppr.append(ind)
    for attr in ("hanging", "hangingChars", "left", "leftChars"):
        ind.attrib.pop(qn(f"w:{attr}"), None)
    ind.set(qn("w:firstLine"), str(int(round(2.0 * body_pt * 20.0))))
    ind.set(qn("w:firstLineChars"), "200")


def _set_hanging_indent(paragraph, hang_pt: float = 21.0) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    ind = ppr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        ppr.append(ind)
    for attr in ("firstLine", "firstLineChars", "leftChars", "hangingChars"):
        ind.attrib.pop(qn(f"w:{attr}"), None)
    twips = str(int(round(hang_pt * 20.0)))
    ind.set(qn("w:left"), twips)
    ind.set(qn("w:hanging"), twips)


def _set_cell_borders(cell, **kwargs: dict[str, Any] | None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = tc_pr.find(qn("w:tcBorders"))
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        if edge not in kwargs:
            continue
        spec = kwargs[edge]
        tag = qn(f"w:{edge}")
        existing = tc_borders.find(tag)
        if existing is not None:
            tc_borders.remove(existing)
        el = OxmlElement(f"w:{edge}")
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), str(spec.get("val", "single")))
            el.set(qn("w:sz"), str(spec.get("sz", 6)))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), str(spec.get("color", "222222")))
        tc_borders.append(el)


def _set_cell_margins(cell, top_dxa: int = 70, bottom_dxa: int = 70, left_dxa: int = 90, right_dxa: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for edge, val in (("top", top_dxa), ("bottom", bottom_dxa), ("left", left_dxa), ("right", right_dxa)):
        tag = qn(f"w:{edge}")
        existing = tc_mar.find(tag)
        if existing is not None:
            tc_mar.remove(existing)
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tc_mar.append(el)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    existing = tc_pr.find(qn("w:shd"))
    if existing is not None:
        tc_pr.remove(existing)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _add_page_number_field(paragraph, font_size: float = 9.0) -> None:
    run1 = paragraph.add_run("第 ")
    _set_run_font(run1, east_asia="宋体", ascii_font="Times New Roman", size_pt=font_size, color_rgb=(85, 85, 85))

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    r_pg = paragraph.add_run()
    _set_run_font(r_pg, east_asia="宋体", ascii_font="Times New Roman", size_pt=font_size, color_rgb=(85, 85, 85))
    r_pg._r.append(fld_begin)
    r_pg._r.append(instr)
    r_pg._r.append(fld_sep)
    r_pg._r.append(fld_end)

    run2 = paragraph.add_run(" 页")
    _set_run_font(run2, east_asia="宋体", ascii_font="Times New Roman", size_pt=font_size, color_rgb=(85, 85, 85))


def _style_three_line_table(table, compact: bool = False) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = table._tbl.tblPr
    existing_borders = tbl_pr.find(qn("w:tblBorders"))
    if existing_borders is not None:
        tbl_pr.remove(existing_borders)
    tbl_borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="111111"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="111111"/>'
        '<w:left w:val="nil"/>'
        '<w:right w:val="nil"/>'
        '<w:insideH w:val="nil"/>'
        '<w:insideV w:val="nil"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(tbl_borders)

    font_pt = 8.5 if compact else 9.0
    pad_v = 45 if compact else 65
    pad_h = 65 if compact else 85

    n_rows = len(table.rows)
    for r_idx, row in enumerate(table.rows):
        if r_idx == 0:
            tr_pr = row._tr.get_or_add_trPr()
            if tr_pr.find(qn("w:tblHeader")) is None:
                tr_pr.append(OxmlElement("w:tblHeader"))
        tr_pr = row._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:cantSplit")) is None:
            tr_pr.append(OxmlElement("w:cantSplit"))

        for c_idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top_dxa=pad_v, bottom_dxa=pad_v, left_dxa=pad_h, right_dxa=pad_h)
            if r_idx == 0:
                _set_cell_shading(cell, "F2F5F9")
                _set_cell_borders(
                    cell,
                    top={"val": "single", "sz": 12, "color": "111111"},
                    bottom={"val": "single", "sz": 6, "color": "333333"},
                    left=None,
                    right=None,
                )
            elif r_idx == n_rows - 1:
                _set_cell_borders(
                    cell,
                    top=None,
                    bottom={"val": "single", "sz": 12, "color": "111111"},
                    left=None,
                    right=None,
                )
            else:
                _set_cell_borders(cell, top=None, bottom=None, left=None, right=None)

            for p in cell.paragraphs:
                _clear_paragraph_indent(p)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.08 if compact else 1.15
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    _set_run_font(
                        run,
                        east_asia="黑体" if r_idx == 0 else "宋体",
                        ascii_font="Times New Roman",
                        size_pt=font_pt,
                        bold=True if r_idx == 0 else run.bold,
                        color_rgb=(17, 24, 39),
                    )


def _prepend_cover_page(
    doc: Document,
    title: str,
    subtitle: str,
    version_tag: str,
    header_text: str,
    compact: bool = False,
    github_url: str = "https://github.com/KeZhong214/saps-conformal-asr",
    clean_cover: bool = False,
) -> None:
    """Insert a standalone academic cover page before the Pandoc-converted body."""
    body = doc._body._body
    first_body_el = body[0] if len(body) > 0 else None

    # Create a temporary scratch document to build cover XML cleanly, then prepend its elements
    cover_doc = Document()

    def add_centered_p(
        text: str,
        size_pt: float,
        bold: bool = False,
        east_asia: str = "黑体",
        space_before: float = 0.0,
        space_after: float = 6.0,
        color_rgb: tuple[int, int, int] = (17, 24, 39),
    ):
        p = cover_doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        _set_run_font(r, east_asia=east_asia, ascii_font="Times New Roman", size_pt=size_pt, bold=bold, color_rgb=color_rgb)
        return p

    if clean_cover:
        add_centered_p("《机器学习》课程期末研究报告", size_pt=16, bold=True, east_asia="黑体", space_before=56, space_after=44, color_rgb=(30, 58, 138))
    else:
        add_centered_p("《机器学习》课程期末研究报告", size_pt=16, bold=True, east_asia="黑体", space_before=48, space_after=8, color_rgb=(30, 58, 138))
        add_centered_p(version_tag, size_pt=11, bold=False, east_asia="楷体", space_before=0, space_after=36, color_rgb=(75, 85, 99))

    # Top horizontal accent bar via single-cell table
    bar = cover_doc.add_table(rows=1, cols=1)
    bar.alignment = WD_TABLE_ALIGNMENT.CENTER
    bar.rows[0].cells[0].width = Inches(5.6)
    _set_cell_borders(
        bar.rows[0].cells[0],
        top={"val": "single", "sz": 18, "color": "1E3A8A"},
        bottom=None,
        left=None,
        right=None,
    )

    add_centered_p(title, size_pt=20, bold=True, east_asia="黑体", space_before=18, space_after=12, color_rgb=(15, 23, 42))
    add_centered_p(subtitle, size_pt=12, bold=False, east_asia="宋体", space_before=0, space_after=18, color_rgb=(51, 65, 85))

    bar2 = cover_doc.add_table(rows=1, cols=1)
    bar2.alignment = WD_TABLE_ALIGNMENT.CENTER
    bar2.rows[0].cells[0].width = Inches(5.6)
    _set_cell_borders(
        bar2.rows[0].cells[0],
        top=None,
        bottom={"val": "single", "sz": 12, "color": "1E3A8A"},
        left=None,
        right=None,
    )

    if clean_cover:
        spacer = cover_doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(72)
        spacer.paragraph_format.space_after = Pt(0)
    else:
        add_centered_p(
            "阅读与复现原论文：Jianguo Huang, Huajun Xi, Linjun Zhang, Huaxiu Yao, Yue Qiu, Hongxin Wei\n"
            "\"Conformal Prediction for Deep Classifier via Label Ranking\" (ICML 2024, CCF-A)",
            size_pt=10.5,
            bold=False,
            east_asia="宋体",
            space_before=24,
            space_after=8,
            color_rgb=(55, 65, 81),
        )

        if github_url:
            add_centered_p(
                f"开源代码与复现仓库：{github_url}",
                size_pt=10.0,
                bold=False,
                east_asia="宋体",
                space_before=0,
                space_after=40,
                color_rgb=(30, 58, 138),
            )

    meta_rows = [
        ("课程名称", "机器学习"),
        ("学生姓名", "周航北"),
        ("学    号", "2026286560251"),
        ("学    院", "前沿交叉学科研究院"),
        ("任课教师", "袁成"),
        ("完成日期", "2026 年 12 月"),
    ]
    meta_tbl = cover_doc.add_table(rows=len(meta_rows), cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (label, val) in enumerate(meta_rows):
        c0, c1 = meta_tbl.rows[idx].cells[0], meta_tbl.rows[idx].cells[1]
        c0.width = Inches(1.4)
        c1.width = Inches(3.2)
        _set_cell_margins(c0, top_dxa=90, bottom_dxa=90, left_dxa=80, right_dxa=80)
        _set_cell_margins(c1, top_dxa=90, bottom_dxa=90, left_dxa=80, right_dxa=80)
        _set_cell_borders(c0, top=None, bottom=None, left=None, right=None)
        _set_cell_borders(
            c1,
            top=None,
            bottom={"val": "single", "sz": 4, "color": "94A3B8"} if "_" not in val else None,
            left=None,
            right=None,
        )
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(f"{label}：")
        _set_run_font(r0, east_asia="黑体", ascii_font="Times New Roman", size_pt=12.5, bold=True, color_rgb=(30, 41, 59))
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p1.add_run(val)
        _set_run_font(r1, east_asia="宋体", ascii_font="Times New Roman", size_pt=12.5, bold=False, color_rgb=(15, 23, 42))

    # End cover with a next-page section break so the body section has independent headers/footers & page numbering
    sec_p = cover_doc.add_paragraph()
    sec_p_pr = sec_p._p.get_or_add_pPr()
    cover_sect_pr = parse_xml(
        f'<w:sectPr {nsdecls("w")}>'
        '<w:type w:val="nextPage"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
        '<w:titlePg/>'
        "</w:sectPr>"
    )
    sec_p_pr.append(cover_sect_pr)

    # Copy cover elements before first_body_el
    cover_children = [el for el in list(cover_doc._body._body) if el.tag != qn("w:sectPr")]
    if first_body_el is not None:
        for el in cover_children:
            first_body_el.addprevious(el)
    else:
        for el in cover_children:
            body.append(el)

    # Configure body section (the trailing sectPr of doc)
    body_sec = doc.sections[-1]
    body_sec.page_width = Cm(21.0)
    body_sec.page_height = Cm(29.7)
    margin_cm = 1.85 if compact else 2.4
    body_sec.top_margin = Cm(margin_cm)
    body_sec.bottom_margin = Cm(margin_cm)
    body_sec.left_margin = Cm(margin_cm)
    body_sec.right_margin = Cm(margin_cm)
    body_sec.different_first_page_header_footer = False

    # Restart page numbering at 1 on body page 1
    sect_pr = body_sec._sectPr
    existing_pgnum = sect_pr.find(qn("w:pgNumType"))
    if existing_pgnum is not None:
        sect_pr.remove(existing_pgnum)
    pg_num_type = OxmlElement("w:pgNumType")
    pg_num_type.set(qn("w:start"), "1")
    sect_pr.append(pg_num_type)

    # Header & footer for body section
    body_sec.header.is_linked_to_previous = False
    hp = body_sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run(header_text)
    _set_run_font(hr, east_asia="宋体", ascii_font="Times New Roman", size_pt=8.5, color_rgb=(100, 116, 139))

    body_sec.footer.is_linked_to_previous = False
    fp = body_sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_page_number_field(fp, font_size=9.0)


def _style_body_and_figures(doc: Document, compact: bool = False) -> None:
    body_pt = 9.5 if compact else 11.0
    h1_pt = 13.0 if compact else 15.0
    h2_pt = 11.0 if compact else 13.0
    h3_pt = 10.0 if compact else 11.5
    line_sp = 1.15 if compact else 1.32
    continuation_prefixes = ("其中", "式中", "并输出", "则对任意", "因此必然有", "则在正测度区间")

    prev_was_display_math = False
    for p in doc.paragraphs:
        st_name = (p.style.name or "").lower() if p.style else ""
        has_drawing = bool(p._p.findall(f".//{qn('w:drawing')}"))
        has_omath_para = bool(p._p.findall(f".//{qn('m:oMathPara')}"))

        if has_drawing:
            _clear_paragraph_indent(p)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4 if compact else 8)
            p.paragraph_format.space_after = Pt(2 if compact else 4)
            p.paragraph_format.keep_with_next = True
            # Normalize inline image width so wide figures fit cleanly within page width
            max_w_emu = int(Inches(5.7 if compact else 6.0))
            for extent in p._p.findall(f".//{qn('wp:extent')}"):
                cx = int(extent.get("cx", "0"))
                cy = int(extent.get("cy", "0"))
                if cx > max_w_emu and cx > 0:
                    scale = max_w_emu / float(cx)
                    extent.set("cx", str(int(cx * scale)))
                    extent.set("cy", str(int(cy * scale)))
            for a_ext in p._p.findall(f".//{qn('a:ext')}"):
                cx = int(a_ext.get("cx", "0"))
                cy = int(a_ext.get("cy", "0"))
                if cx > max_w_emu and cx > 0:
                    scale = max_w_emu / float(cx)
                    a_ext.set("cx", str(int(cx * scale)))
                    a_ext.set("cy", str(int(cy * scale)))
            prev_was_display_math = False
            continue

        if has_omath_para:
            _clear_paragraph_indent(p)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3 if compact else 5)
            p.paragraph_format.space_after = Pt(3 if compact else 5)
            prev_was_display_math = True
            continue

        txt = p.text.strip()
        ppr = p._p.pPr
        is_list_item = (ppr is not None and ppr.find(qn("w:numPr")) is not None) or ("list" in st_name)

        if st_name.startswith("heading 1"):
            _clear_paragraph_indent(p)
            p.paragraph_format.space_before = Pt(9 if compact else 14)
            p.paragraph_format.space_after = Pt(4 if compact else 7)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, east_asia="黑体", ascii_font="Times New Roman", size_pt=h1_pt, bold=True, color_rgb=(23, 37, 84))
        elif st_name.startswith("heading 2"):
            _clear_paragraph_indent(p)
            p.paragraph_format.space_before = Pt(6 if compact else 10)
            p.paragraph_format.space_after = Pt(3 if compact else 5)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, east_asia="黑体", ascii_font="Times New Roman", size_pt=h2_pt, bold=True, color_rgb=(30, 58, 138))
        elif st_name.startswith("heading 3"):
            _clear_paragraph_indent(p)
            p.paragraph_format.space_before = Pt(4 if compact else 7)
            p.paragraph_format.space_after = Pt(2 if compact else 4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, east_asia="黑体", ascii_font="Times New Roman", size_pt=h3_pt, bold=True, color_rgb=(30, 41, 59))
        elif txt.startswith("图 ") or txt.startswith("图") and re.match(r"^图\s*\d", txt):
            _clear_paragraph_indent(p)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(5 if compact else 8)
            for r in p.runs:
                _set_run_font(r, east_asia="楷体", ascii_font="Times New Roman", size_pt=8.5 if compact else 9.5, color_rgb=(51, 65, 85))
        elif txt.startswith("表 ") or txt.startswith("表") and re.match(r"^表\s*\d", txt):
            _clear_paragraph_indent(p)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5 if compact else 8)
            p.paragraph_format.space_after = Pt(2 if compact else 4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, east_asia="黑体", ascii_font="Times New Roman", size_pt=9.0 if compact else 10.0, bold=True, color_rgb=(15, 23, 42))
        elif re.match(r"^\[\d+\]\s", txt):
            _set_hanging_indent(p, hang_pt=19.0 if compact else 21.0)
            p.paragraph_format.line_spacing = 1.12 if compact else 1.22
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.5 if compact else 2.5)
            for r in p.runs:
                _set_run_font(r, east_asia="宋体", ascii_font="Times New Roman", size_pt=body_pt - 0.5, color_rgb=(20, 20, 20))
        else:
            p.paragraph_format.line_spacing = line_sp
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.5 if compact else 2.5)
            if is_list_item:
                pass
            elif not txt:
                _clear_paragraph_indent(p)
            elif prev_was_display_math and any(txt.startswith(pref) for pref in continuation_prefixes):
                _clear_paragraph_indent(p)
            else:
                _set_first_line_indent_2chars(p, body_pt=body_pt)
            for r in p.runs:
                if r.style and "code" in (r.style.name or "").lower():
                    _set_run_font(r, east_asia="宋体", ascii_font="Consolas", size_pt=body_pt - 1.0)
                else:
                    _set_run_font(r, east_asia="宋体", ascii_font="Times New Roman", size_pt=body_pt, color_rgb=(20, 20, 20))

        prev_was_display_math = False

    for tbl in doc.tables:
        _style_three_line_table(tbl, compact=compact)


def verify_docx_structure(docx_path: Path, min_omml: int = 20, min_images: int = 4, min_tables: int = 4) -> dict[str, Any]:
    doc = Document(str(docx_path))
    xml_str = doc._body._body.xml
    n_omath = len(re.findall(r"<m:oMath\b", xml_str))
    n_omath_para = len(re.findall(r"<m:oMathPara\b", xml_str))
    n_images = len(re.findall(r"<w:drawing\b", xml_str))
    n_tables = len(doc.tables)
    n_indented = len(re.findall(r'w:firstLineChars="200"', xml_str))
    n_superscripts = len(re.findall(r'<w:vertAlign[^>]*w:val="superscript"', xml_str))
    n_footnotes = len(re.findall(r"<w:footnoteReference\b", xml_str))
    raw_dollar_hits = []
    raw_caret_hits = []
    for idx, p in enumerate(doc.paragraphs):
        if "$$" in p.text or re.search(r"\\(?:frac|sum|mathbb|mathcal|operatorname|hat\{)", p.text):
            raw_dollar_hits.append({"para_idx": idx, "snippet": p.text[:120]})
        if "^[" in p.text or "]^" in p.text:
            raw_caret_hits.append({"para_idx": idx, "snippet": p.text[:120]})

    stats = {
        "docx": str(docx_path),
        "omml_inline_or_total": n_omath,
        "omml_display_blocks": n_omath_para,
        "embedded_images": n_images,
        "tables": n_tables,
        "body_indented_2chars": n_indented,
        "superscript_runs": n_superscripts,
        "footnote_refs": n_footnotes,
        "raw_latex_hits": raw_dollar_hits,
        "raw_caret_hits": raw_caret_hits,
        "pass": (
            n_omath >= min_omml
            and n_images >= min_images
            and n_tables >= min_tables
            and n_indented >= 15
            and n_superscripts >= 16
            and n_footnotes == 0
            and len(raw_dollar_hits) == 0
            and len(raw_caret_hits) == 0
        ),
    }
    return stats


def build_docx(
    md_path: Path,
    out_docx: Path,
    title: str,
    subtitle: str,
    version_tag: str,
    header_text: str,
    resource_dirs: list[Path],
    compact: bool = False,
    min_omml: int = 20,
    min_images: int = 4,
    min_tables: int = 4,
    github_url: str = "https://github.com/KeZhong214/saps-conformal-asr",
    clean_cover: bool = False,
) -> dict[str, Any]:
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    res_path = ";".join(str(p.resolve()) for p in resource_dirs)
    with tempfile.TemporaryDirectory() as td:
        raw_docx = Path(td) / "pandoc_raw.docx"
        pypandoc.convert_file(
            str(md_path),
            to="docx",
            format="markdown-inline_notes+superscript+tex_math_dollars+pipe_tables+table_captions+fenced_code_blocks+raw_tex",
            outputfile=str(raw_docx),
            extra_args=[
                "--standalone",
                f"--resource-path={res_path}",
            ],
        )
        doc = Document(str(raw_docx))
        _style_body_and_figures(doc, compact=compact)
        _prepend_cover_page(
            doc,
            title=title,
            subtitle=subtitle,
            version_tag=version_tag,
            header_text=header_text,
            compact=compact,
            github_url=github_url,
            clean_cover=clean_cover,
        )
        doc.save(str(out_docx))

    stats = verify_docx_structure(out_docx, min_omml=min_omml, min_images=min_images, min_tables=min_tables)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if not stats["pass"]:
        raise RuntimeError(f"DOCX structural verification failed: {stats}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build styled Word (.docx) academic report with native OMML math.")
    parser.add_argument("--md", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", type=str, required=True)
    parser.add_argument("--subtitle", type=str, required=True)
    parser.add_argument("--version-tag", type=str, default="完整电子版报告")
    parser.add_argument("--header-text", type=str, default="《机器学习》期末报告 — 基于标签排序的深度分类器共形预测研究")
    parser.add_argument("--resource-dir", type=Path, action="append", default=[])
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--min-omml", type=int, default=20)
    parser.add_argument("--min-images", type=int, default=4)
    parser.add_argument("--min-tables", type=int, default=4)
    parser.add_argument("--github-url", type=str, default="https://github.com/KeZhong214/saps-conformal-asr")
    parser.add_argument("--clean-cover", action="store_true")
    args = parser.parse_args()

    res_dirs = list(args.resource_dir) or [args.md.parent]
    build_docx(
        md_path=args.md,
        out_docx=args.out,
        title=args.title,
        subtitle=args.subtitle,
        version_tag=args.version_tag,
        header_text=args.header_text,
        resource_dirs=res_dirs,
        compact=args.compact,
        min_omml=args.min_omml,
        min_images=args.min_images,
        min_tables=args.min_tables,
        github_url=args.github_url,
        clean_cover=args.clean_cover,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
