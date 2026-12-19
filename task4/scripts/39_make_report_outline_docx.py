# -*- coding: utf-8 -*-
"""Convert 课程报告纲要.md into a formatted Word outline with cover and TOC field."""
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = r'D:/task_yolo/task4'
MD = os.path.join(ROOT, '课程报告纲要.md')
OUT = os.path.join(ROOT, '课程报告纲要.docx')

BODY_FONT = '宋体'
HEAD_FONT = '微软雅黑'
INK = RGBColor(0x33, 0x33, 0x33)
GRAY = RGBColor(0x80, 0x80, 0x80)


def set_run_font(run, name=BODY_FONT, size=10.5, bold=None, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    rFonts.set(qn('w:eastAsia'), name)


def shade(cell, color='F4EEDC'):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), color)
    tcPr.append(shd)


def set_style(doc):
    normal = doc.styles['Normal']
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), BODY_FONT)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(3)
    for name, size in (('Heading 1', 16), ('Heading 2', 13), ('Heading 3', 11.5)):
        st = doc.styles[name]
        st.font.name = HEAD_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x4E, 0x3B, 0x30)
        st.element.rPr.rFonts.set(qn('w:eastAsia'), HEAD_FONT)
        st.paragraph_format.space_before = Pt(12 if name == 'Heading 1' else 8)
        st.paragraph_format.space_after = Pt(6)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fldChar = OxmlElement('w:fldChar')
    fldChar.set(qn('w:fldCharType'), 'begin')
    instr = OxmlElement('w:instrText')
    instr.set(qn('xml:space'), 'preserve')
    instr.text = 'PAGE'
    sep = OxmlElement('w:fldChar')
    sep.set(qn('w:fldCharType'), 'separate')
    t = OxmlElement('w:t')
    t.text = '1'
    end = OxmlElement('w:fldChar')
    end.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar)
    run._r.append(instr)
    run._r.append(sep)
    run._r.append(t)
    run._r.append(end)


def add_toc(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    fldChar = OxmlElement('w:fldChar')
    fldChar.set(qn('w:fldCharType'), 'begin')
    instr = OxmlElement('w:instrText')
    instr.set(qn('xml:space'), 'preserve')
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    sep = OxmlElement('w:fldChar')
    sep.set(qn('w:fldCharType'), 'separate')
    t = OxmlElement('w:t')
    t.text = '右键此处选择“更新域”生成目录'
    end = OxmlElement('w:fldChar')
    end.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar)
    run._r.append(instr)
    run._r.append(sep)
    run._r.append(t)
    run._r.append(end)


def add_cover(doc):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('《机器学习》课程考核报告')
    set_run_font(r, HEAD_FONT, 16, True, RGBColor(0x4E, 0x3B, 0x30))
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('基于 YOLO11 与时空约束的\n螺母对角拧紧顺序检测')
    set_run_font(r, HEAD_FONT, 24, True, RGBColor(0x4E, 0x3B, 0x30))
    for _ in range(3):
        doc.add_paragraph()
    fields = [('姓    名', '________________'), ('学    号', '________________'),
              ('专业班级', '________________'), ('指导教师', '________________')]
    for k, v in fields:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f'{k}：{v}')
        set_run_font(r, BODY_FONT, 14, False, INK)
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('2026 年 12 月')
    set_run_font(r, BODY_FONT, 14, False, INK)
    doc.add_page_break()


def add_md_inline(paragraph, text):
    # strip markdown bold/backticks, preserve text
    text = text.replace('**', '').replace('`', '')
    text = text.replace('☐', '☐')
    r = paragraph.add_run(text)
    set_run_font(r, BODY_FONT, 10.5, False, INK)


def parse_table(lines, doc):
    data = []
    for ln in lines:
        cells = [c.strip().replace('**', '').replace('`', '') for c in ln.strip().strip('|').split('|')]
        if all(set(c) <= set('-: ') for c in cells):
            continue
        data.append(cells)
    if not data:
        return
    cols = max(len(r) for r in data)
    table = doc.add_table(rows=0, cols=cols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(data):
        cells = table.add_row().cells
        for j in range(cols):
            txt = row[j] if j < len(row) else ''
            cells[j].text = ''
            p = cells[j].paragraphs[0]
            r = p.add_run(txt)
            set_run_font(r, BODY_FONT, 9, i == 0, INK)
            if i == 0:
                shade(cells[j], '4E3B30')
                r.font.color.rgb = RGBColor(0xF4, 0xEE, 0xDC)
            elif i % 2 == 0:
                shade(cells[j], 'F4EEDC')
    doc.add_paragraph()


def main():
    doc = Document()
    set_style(doc)
    sec = doc.sections[0]
    sec.top_margin = Cm(2.54); sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.8); sec.right_margin = Cm(2.8)
    sec.different_first_page_header_footer = True
    # header / footer
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = hp.add_run('机器学习课程考核 · 任务四  报告纲要')
    set_run_font(hr, BODY_FONT, 9, False, GRAY)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(fp)

    add_cover(doc)
    p = doc.add_paragraph()
    r = p.add_run('目  录')
    set_run_font(r, HEAD_FONT, 18, True, RGBColor(0x4E, 0x3B, 0x30))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_toc(doc)
    doc.add_page_break()

    lines = open(MD, encoding='utf-8').read().splitlines()
    i = 0
    first_title_skipped = False
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.startswith('```'):
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith('```'):
                code.append(lines[i]); i += 1
            i += 1
            for c in code:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.line_spacing = 1.0
                r = p.add_run(c)
                set_run_font(r, 'Consolas', 9, False, RGBColor(0x33, 0x33, 0x33))
            continue
        if ln.startswith('|'):
            tbl = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                tbl.append(lines[i]); i += 1
            parse_table(tbl, doc)
            continue
        if ln.startswith('# '):
            if not first_title_skipped:
                first_title_skipped = True
                i += 1
                continue
            p = doc.add_heading(ln[2:].strip(), level=1)
            i += 1
            continue
        if ln.startswith('## '):
            doc.add_heading(ln[3:].strip(), level=1)
        elif ln.startswith('### '):
            doc.add_heading(ln[4:].strip(), level=2)
        elif ln.startswith('> '):
            p = doc.add_paragraph()
            r = p.add_run(ln[2:].strip().replace('**', '').replace('`', ''))
            set_run_font(r, BODY_FONT, 10, False, GRAY)
            r.font.italic = True
            p.paragraph_format.left_indent = Cm(0.6)
        elif ln.startswith('- '):
            p = doc.add_paragraph(style='List Bullet')
            add_md_inline(p, ln[2:].strip())
        elif re.match(r'^\d+\.\s+', ln):
            p = doc.add_paragraph(style='List Number')
            add_md_inline(p, re.sub(r'^\d+\.\s+', '', ln))
        elif ln.strip() == '---':
            pass
        else:
            p = doc.add_paragraph()
            add_md_inline(p, ln.strip())
        i += 1

    doc.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()
