# -*- coding: utf-8 -*-
"""Build the final course report (docx) for task 4 on top of the official cover template.

The cover page is taken verbatim from 附件二 of 2026学年机器学习考核题目.docx; body content,
figures, tables, equations and code blocks are generated from the real experiment results
stored in task4/results, task4/outputs and task4/runs.
"""
import os

import docx
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = r'D:/task_yolo/task4'
SRC = r'D:/task_yolo/2026学年机器学习考核题目.docx'
OUT = os.path.join(ROOT, '刘涵熙3124002459.docx')

MNS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'

BODY_FONT = '宋体'
HEAD_FONT = '黑体'
EN_FONT = 'Times New Roman'
CODE_FONT = 'Consolas'
TEXT_WIDTH_CM = 14.65

FIG = os.path.join(ROOT, 'ppt_assets')
RESULTS = os.path.join(ROOT, 'results')
OUTPUTS = os.path.join(ROOT, 'outputs')


# --------------------------------------------------------------------------- #
# low level helpers
# --------------------------------------------------------------------------- #
def set_run_font(run, cn=BODY_FONT, size=12, bold=False, en=None, italic=False):
    en = en or cn
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    for attr in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if rFonts.get(qn(attr)) is not None:
            del rFonts.attrib[qn(attr)]
    rFonts.set(qn('w:ascii'), en)
    rFonts.set(qn('w:hAnsi'), en)
    rFonts.set(qn('w:eastAsia'), cn)


def style_fonts(style, cn, en, size, bold=False):
    style.font.name = en
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    for attr in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if rFonts.get(qn(attr)) is not None:
            del rFonts.attrib[qn(attr)]
    rFonts.set(qn('w:ascii'), en)
    rFonts.set(qn('w:hAnsi'), en)
    rFonts.set(qn('w:eastAsia'), cn)
    color = rPr.find(qn('w:color'))
    if color is None:
        color = OxmlElement('w:color')
        rPr.append(color)
    color.set(qn('w:val'), '000000')
    for attr in ('w:themeColor', 'w:themeShade', 'w:themeTint'):
        if color.get(qn(attr)) is not None:
            del color.attrib[qn(attr)]


def new_style(doc, name, cn=BODY_FONT, en=EN_FONT, size=12, bold=False,
              outline=None, based_on='Normal'):
    st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    st.base_style = doc.styles[based_on]
    st.quick_style = True
    style_fonts(st, cn, en, size, bold)
    pf = st.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.0
    if outline is not None:
        pPr = st.element.get_or_add_pPr()
        ol = OxmlElement('w:outlineLvl')
        ol.set(qn('w:val'), str(outline))
        pPr.append(ol)
    return st


def set_outline(style, level):
    pPr = style.element.get_or_add_pPr()
    for el in pPr.findall(qn('w:outlineLvl')):
        pPr.remove(el)
    ol = OxmlElement('w:outlineLvl')
    ol.set(qn('w:val'), str(level))
    pPr.append(ol)


def add_field(paragraph, instr, placeholder=''):
    r = paragraph.add_run()
    fld = OxmlElement('w:fldChar')
    fld.set(qn('w:fldCharType'), 'begin')
    r._r.append(fld)
    r2 = paragraph.add_run()
    it = OxmlElement('w:instrText')
    it.set(qn('xml:space'), 'preserve')
    it.text = f' {instr} '
    r2._r.append(it)
    r3 = paragraph.add_run()
    sep = OxmlElement('w:fldChar')
    sep.set(qn('w:fldCharType'), 'separate')
    r3._r.append(sep)
    if placeholder:
        run = paragraph.add_run(placeholder)
        set_run_font(run, BODY_FONT, 10.5, en=EN_FONT)
    r4 = paragraph.add_run()
    end = OxmlElement('w:fldChar')
    end.set(qn('w:fldCharType'), 'end')
    r4._r.append(end)


# --------------------------------------------------------------------------- #
# OMML equation builders
# --------------------------------------------------------------------------- #
def _esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def mr(t):
    return f'<m:r><m:t xml:space="preserve">{_esc(t)}</m:t></m:r>'


def mtext(t):
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t xml:space="preserve">{_esc(t)}</m:t></m:r>'


def msub(b, s):
    return f'<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>'


def msup(b, s):
    return f'<m:sSup><m:e>{b}</m:e><m:sup>{s}</m:sup></m:sSup>'


def msubsup(b, sub, sup):
    return f'<m:sSubSup><m:e>{b}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>'


def mfrac(n, d):
    return f'<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>'


def mdel(inner, beg='(', end=')'):
    return (f'<m:d><m:dPr><m:begChr m:val="{_esc(beg)}"/><m:endChr m:val="{_esc(end)}"/>'
            f'</m:dPr><m:e>{inner}</m:e></m:d>')


def mnary(sub, sup, body, chr_='∑'):
    return (f'<m:nary><m:naryPr><m:chr m:val="{_esc(chr_)}"/><m:limLoc m:val="undOvr"/>'
            f'</m:naryPr><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body}</m:e></m:nary>')


def macc(base, chr_='^'):
    return f'<m:acc><m:accPr><m:chr m:val="{_esc(chr_)}"/></m:accPr><m:e>{base}</m:e></m:acc>'


# --------------------------------------------------------------------------- #
# document builders
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self, doc):
        self.doc = doc

    def h1(self, text):
        p = self.doc.add_paragraph(text, style='Heading 1')
        for r in p.runs:
            set_run_font(r, HEAD_FONT, 16, True, EN_FONT)
        return p

    def h2(self, text):
        p = self.doc.add_paragraph(text, style='Heading 2')
        for r in p.runs:
            set_run_font(r, HEAD_FONT, 14, True, EN_FONT)
        return p

    def p(self, text, style='BodyCN'):
        p = self.doc.add_paragraph(style=style)
        parts = text.split('**')
        for i, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run(part)
            set_run_font(r, BODY_FONT, 12, bold=(i % 2 == 1), en=EN_FONT)
        return p

    def bullet(self, text, left=24):
        p = self.doc.add_paragraph(style='BodyCN')
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Pt(left)
        r = p.add_run(text)
        set_run_font(r, BODY_FONT, 12, en=EN_FONT)
        return p

    def figure(self, filename, width_cm, caption, base=FIG):
        path = os.path.join(base, filename)
        p = self.doc.add_paragraph(style='Figure')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.keep_together = True
        p.add_run().add_picture(path, width=Cm(width_cm))
        cp = self.doc.add_paragraph(style='Caption')
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(caption)
        set_run_font(r, BODY_FONT, 10.5, en=EN_FONT)

    def table(self, caption, headers, rows, widths, align=None,
              font_size=9.5, header_size=None):
        cp = self.doc.add_paragraph(style='TableCaption')
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.keep_with_next = True
        r = cp.add_run(caption)
        set_run_font(r, BODY_FONT, 10.5, en=EN_FONT)

        ncols = len(headers)
        t = self.doc.add_table(rows=1 + len(rows), cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        align = align or (['left'] + ['center'] * (ncols - 1))
        header_size = header_size or font_size

        tblPr = t._tbl.tblPr
        for old in tblPr.findall(qn('w:tblBorders')):
            tblPr.remove(old)
        borders = OxmlElement('w:tblBorders')
        for name, val, sz in (('top', 'single', '12'), ('bottom', 'single', '12'),
                              ('left', 'nil', '0'), ('right', 'nil', '0'),
                              ('insideH', 'nil', '0'), ('insideV', 'nil', '0')):
            el = OxmlElement(f'w:{name}')
            el.set(qn('w:val'), val)
            if val != 'nil':
                el.set(qn('w:sz'), sz)
                el.set(qn('w:space'), '0')
                el.set(qn('w:color'), '000000')
            borders.append(el)
        tblPr.append(borders)
        layout = OxmlElement('w:tblLayout')
        layout.set(qn('w:type'), 'fixed')
        tblPr.append(layout)
        cell_mar = OxmlElement('w:tblCellMar')
        for side, w in (('top', '20'), ('left', '70'), ('bottom', '20'), ('right', '70')):
            el = OxmlElement(f'w:{side}')
            el.set(qn('w:w'), w)
            el.set(qn('w:type'), 'dxa')
            cell_mar.append(el)
        tblPr.append(cell_mar)

        def fill(cell, text, bold=False, size=10, where='center'):
            cell.text = ''
            p = cell.paragraphs[0]
            p.alignment = {'left': WD_ALIGN_PARAGRAPH.LEFT,
                           'center': WD_ALIGN_PARAGRAPH.CENTER}[where]
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.space_before = Pt(2)
            pf.space_after = Pt(2)
            pf.line_spacing = 1.0
            rr = p.add_run(str(text))
            set_run_font(rr, BODY_FONT, size, bold=bold, en=EN_FONT)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        for j, h in enumerate(headers):
            fill(t.rows[0].cells[j], h, bold=True, size=header_size)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                fill(t.rows[i + 1].cells[j], val, size=font_size, where=align[j])

        # header bottom border
        for cell in t.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcb = OxmlElement('w:tcBorders')
            b = OxmlElement('w:bottom')
            b.set(qn('w:val'), 'single')
            b.set(qn('w:sz'), '6')
            b.set(qn('w:space'), '0')
            b.set(qn('w:color'), '000000')
            tcb.append(b)
            tcPr.append(tcb)

        # fixed column widths + keep table in one page
        for j, w in enumerate(widths):
            t.columns[j].width = Cm(w)
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
            trPr = row._tr.get_or_add_trPr()
            cs = OxmlElement('w:cantSplit')
            cs.set(qn('w:val'), 'true')
            trPr.append(cs)
        th = OxmlElement('w:tblHeader')
        th.set(qn('w:val'), 'true')
        t.rows[0]._tr.get_or_add_trPr().append(th)
        for row in t.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
        return t

    def equation(self, inner, number):
        p = self.doc.add_paragraph(style='Formula')
        p.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
        r1 = p.add_run('\t')
        set_run_font(r1, BODY_FONT, 12, en=EN_FONT)
        omath = parse_xml(f'<m:oMath xmlns:m="{MNS}">{inner}</m:oMath>')
        p._p.append(omath)
        r2 = p.add_run(f'\t({number})')
        set_run_font(r2, BODY_FONT, 12, en=EN_FONT)
        return p

    def code(self, title, code_text):
        cp = self.doc.add_paragraph(style='CodeTitle')
        cp.paragraph_format.keep_with_next = True
        r = cp.add_run(title)
        set_run_font(r, BODY_FONT, 10, bold=True, en=EN_FONT)
        p = self.doc.add_paragraph(style='CodeBlock')
        lines = code_text.strip('\n').split('\n')
        for i, line in enumerate(lines):
            if i:
                p.add_run().add_break()
            r = p.add_run(line if line else ' ')
            set_run_font(r, CODE_FONT, 7.5, en=CODE_FONT)
            rFonts = r._element.rPr.find(qn('w:rFonts'))
            rFonts.set(qn('w:eastAsia'), BODY_FONT)
        return p


# --------------------------------------------------------------------------- #
# cover handling
# --------------------------------------------------------------------------- #
def prepare_cover(doc):
    body = doc.element.body
    children = list(body)
    attach_idx = None
    for i, child in enumerate(children):
        if child.tag == qn('w:p'):
            txt = ''.join(child.xpath('.//w:t/text()'))
            if txt.strip() == '附件二':
                attach_idx = i
                break
    if attach_idx is None:
        raise RuntimeError('cover marker 附件二 not found')
    for child in children[:attach_idx + 1]:
        body.remove(child)

    ps = doc.paragraphs

    def find(prefix):
        for p in ps:
            if p.text.strip().startswith(prefix) or prefix in p.text:
                return p
        raise RuntimeError(f'paragraph not found: {prefix}')

    p_id = find('学    号')
    r = p_id.add_run('          3124002459')
    set_run_font(r, HEAD_FONT, 16, en=HEAD_FONT)

    p_name = find('学生姓名')
    r = p_name.add_run('        刘涵熙')
    set_run_font(r, HEAD_FONT, 16, en=HEAD_FONT)

    p_date = find('年     月')
    p_date.runs[0].text = '                     2026 年  12 月'
    p_date.runs[2].text = '16 日'

    p_head = find('考核内容：')
    p_head.runs[0].text = '考核内容：任务四  螺母对角拧紧顺序检测'
    if len(p_head.runs) > 1:
        p_head.runs[1].text = ''

    # drop the remaining placeholder headings of 附件二
    seen = False
    for child in list(body):
        if child is p_head._p:
            seen = True
            continue
        if seen and child.tag != qn('w:sectPr'):
            body.remove(child)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build():
    doc = docx.Document(SRC)
    prepare_cover(doc)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.header_distance = Cm(1.5)
    sec.footer_distance = Cm(1.6)

    # ---- styles ---------------------------------------------------------
    normal = doc.styles['Normal']
    normal.font.name = EN_FONT
    normal.font.size = Pt(10.5)

    h1 = doc.styles['Heading 1']
    style_fonts(h1, HEAD_FONT, EN_FONT, 16, True)
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(7)
    h1.paragraph_format.line_spacing = 1.2
    h1.paragraph_format.keep_with_next = True
    set_outline(h1, 0)

    h2 = new_style(doc, 'Heading 2', HEAD_FONT, EN_FONT, 14, True, outline=1)
    h2.paragraph_format.space_before = Pt(9)
    h2.paragraph_format.space_after = Pt(4)
    h2.paragraph_format.line_spacing = 1.2
    h2.paragraph_format.keep_with_next = True

    body = new_style(doc, 'BodyCN', BODY_FONT, EN_FONT, 12)
    body.paragraph_format.line_spacing = 1.35
    body.paragraph_format.first_line_indent = Pt(24)
    body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    cap = new_style(doc, 'Caption', BODY_FONT, EN_FONT, 10.5)
    cap.paragraph_format.space_before = Pt(3)
    cap.paragraph_format.space_after = Pt(8)
    cap.paragraph_format.line_spacing = 1.0

    fig = new_style(doc, 'Figure', BODY_FONT, EN_FONT, 12)
    fig.paragraph_format.space_before = Pt(5)
    fig.paragraph_format.space_after = Pt(0)
    fig.paragraph_format.line_spacing = 1.0

    tcap = new_style(doc, 'TableCaption', BODY_FONT, EN_FONT, 10.5)
    tcap.paragraph_format.space_before = Pt(7)
    tcap.paragraph_format.space_after = Pt(3)
    tcap.paragraph_format.line_spacing = 1.0

    formula = new_style(doc, 'Formula', BODY_FONT, EN_FONT, 12)
    formula.paragraph_format.space_before = Pt(3)
    formula.paragraph_format.space_after = Pt(3)
    formula.paragraph_format.line_spacing = 1.15

    ctitle = new_style(doc, 'CodeTitle', BODY_FONT, EN_FONT, 10, True)
    ctitle.paragraph_format.space_before = Pt(7)
    ctitle.paragraph_format.space_after = Pt(2)
    ctitle.paragraph_format.line_spacing = 1.0

    cblock = new_style(doc, 'CodeBlock', BODY_FONT, CODE_FONT, 7.5)
    cblock.paragraph_format.line_spacing = 1.0
    cblock.paragraph_format.space_before = Pt(2)
    cblock.paragraph_format.space_after = Pt(6)
    cblock.paragraph_format.left_indent = Cm(0.25)
    cblock.paragraph_format.right_indent = Cm(0.1)
    cblock.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    ref = new_style(doc, 'RefItem', BODY_FONT, EN_FONT, 9.5)
    ref.paragraph_format.line_spacing = 1.1
    ref.paragraph_format.space_after = Pt(1.5)
    ref.paragraph_format.left_indent = Cm(0.75)
    ref.paragraph_format.first_line_indent = Cm(-0.75)
    ref.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    title_style = new_style(doc, 'PartTitle', HEAD_FONT, EN_FONT, 16, True)
    title_style.paragraph_format.space_before = Pt(0)
    title_style.paragraph_format.space_after = Pt(10)
    title_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    toc_title_style = new_style(doc, 'TocTitleCN', HEAD_FONT, EN_FONT, 14, True)
    toc_title_style.paragraph_format.space_before = Pt(16)
    toc_title_style.paragraph_format.space_after = Pt(6)
    toc_title_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---- header / footer ------------------------------------------------
    sec.different_first_page_header_footer = True
    hp = sec.header.paragraphs[0]
    hp.text = ''
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = hp.add_run('《机器学习》课程考核报告')
    set_run_font(hr, BODY_FONT, 9, en=EN_FONT)
    pPr = hp._p.get_or_add_pPr()
    pbdr = OxmlElement('w:pBdr')
    b = OxmlElement('w:bottom')
    b.set(qn('w:val'), 'single')
    b.set(qn('w:sz'), '6')
    b.set(qn('w:space'), '1')
    b.set(qn('w:color'), '808080')
    pbdr.append(b)
    pPr.append(pbdr)
    hp.paragraph_format.space_after = Pt(0)

    fp = sec.footer.paragraphs[0]
    fp.text = ''
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run('— ')
    set_run_font(r, BODY_FONT, 9, en=EN_FONT)
    add_field(fp, 'PAGE', '1')
    r = fp.add_run(' —')
    set_run_font(r, BODY_FONT, 9, en=EN_FONT)
    for r in fp.runs:
        set_run_font(r, BODY_FONT, 9, en=EN_FONT)

    sec.first_page_header.paragraphs[0].text = ''
    sec.first_page_footer.paragraphs[0].text = ''

    R = Report(doc)

    # ================================================================== #
    # 摘要 + 关键词 + 目录（同一页）
    # ================================================================== #
    p = doc.add_paragraph(style='PartTitle')
    r = p.add_run('摘  要')
    set_run_font(r, HEAD_FONT, 16, True, EN_FONT)

    R.p('阀体装配中四颗法兰螺母需要按对角顺序分步拧紧，人工检查效率低且难以完整记录操作顺序。针对课程任务四，'
        '本文设计并实现了一套基于 YOLO11 与时空约束的视频级螺母对角拧紧顺序检测系统：感知层用 YOLO11n 检测 '
        'hand/nut/wrench，用 YOLO11n-OBB 检测扳手头与法兰四角点，并在扳手头裁剪块上回归钳口三个关键点；时序层'
        '按顺时针固定四个定位点编号，通过相似变换映射到规范坐标，用卡尔曼滤波桥接手部遮挡，并经观测帧闸门与多数值'
        '滤波得到稳定操作段；决策层按对角规则输出操作序列与“正确/错误”判定。数据集按三个视频家族重新划分以消除'
        '帧泄漏。在独立 720p 测试族上，检测与 OBB 模型 mAP@0.5 分别为 0.812 与 0.856；用目标相机 25–32 帧做同域'
        '微调后分别提升到 0.886 与 0.948；钳口关键点 PCK@0.1 由 0.735 提升到 0.957；正确顺序片段的序列与标注'
        '完全一致、逐帧一致率 0.981，按错误顺序拼接的验证视频被判为 WRONG。实验表明，跨相机域差异、小目标与遮挡'
        '是主要瓶颈，少量目标域数据与裁剪关键点的收益高于盲目增大模型或扩充数据。')

    p = doc.add_paragraph(style='BodyCN')
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(8)
    r = p.add_run('关键词：')
    set_run_font(r, HEAD_FONT, 12, True, EN_FONT)
    r = p.add_run('YOLO11；旋转目标检测；钳口关键点；卡尔曼滤波；螺母拧紧顺序；时空约束')
    set_run_font(r, BODY_FONT, 12, en=EN_FONT)

    p = doc.add_paragraph(style='TocTitleCN')
    r = p.add_run('目  录')
    set_run_font(r, HEAD_FONT, 14, True, EN_FONT)

    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.45
    add_field(p, 'TOC \\o "1-1" \\h \\z \\u', '（在 Word 中右键此处选择“更新域”生成目录）')

    doc.add_page_break()

    # ================================================================== #
    # 一、任务描述
    # ================================================================== #
    R.h1('一、任务描述')
    R.h2('1.1 研究背景与意义')
    R.p('螺纹紧固是机械装配的基础工序。对于阀体等带圆形法兰的零件，四颗螺母通常需要按对角顺序分步拧紧：先拧紧'
        '一组对角螺母，再拧紧另一组，使法兰面受力均匀、密封垫片压缩一致；若按相邻顺序拧紧，法兰易翘曲或偏斜，'
        '密封面受力不均，可能导致泄漏。目前这类检查多依赖工人自检，难以逐帧记录拧的是哪颗螺母，也难以追溯是否'
        '按对角顺序完成。利用视觉方法自动识别扳手、螺母与法兰位置，再结合帧间时序信息还原操作顺序，是一条无需'
        '改造现有工具、可支持质量追溯的低成本技术路线。')

    R.h2('1.2 任务定义')
    R.p('输入为一段阀体螺母拧紧操作视频；输出为操作访问螺母的先后序列，以及依据对角规则给出的“顺序正确/顺序'
        '错误”判定，同时保存带检测框、螺母编号、当前操作与判定结果的视频和逐帧 CSV/JSON 记录。视觉检测需识别'
        '扳手（wrench）、螺母（nut）、手（hand）三类目标，旋转框任务还需识别扳手头（wrench_head）与法兰四角'
        '定位点（valve_dot）。法兰四个角点按顺时针固定编号为 1~4，整个视频中保持不变。一次完整操作示例为 '
        '[4, 2, 3, 1]：先拧 4 号，再拧其对角方向的 2 号，然后拧 3 号，最后拧 1 号。图1 为系统在真实视频帧上的'
        '运行效果。')
    R.figure('frame_correct.jpg', 9.6,
             '图1  系统在正确顺序视频片段上的检测与判定结果（序列 [4,2,3,1]，判定 OK）')

    R.h2('1.3 主要难点')
    R.p('（1）小目标与遮挡。valve_dot 中位尺寸仅约 17×17 像素，wrench_head 约 53×50 像素；手掌和手指频繁遮挡'
        '扳手头与法兰点，部分帧只能看到一两颗螺母。')
    R.p('（2）目标与相机同时运动。阀体常被拿起并旋转，相机也随之移动，同一螺母在不同帧中的位置和朝向变化较大，'
        '不能依靠固定区域判断。')
    R.p('（3）接触与悬空难区分。扳手头悬停在螺母上方与真正套入咬合在二维图像上非常相似，仅凭检测框重叠容易'
        '产生误操作记录。')
    R.p('（4）跨相机域差异与时序稀疏。训练数据主要来自 1080p 视频，测试数据来自另一台 720p 相机，零样本泛化'
        '下降；课程未提供原始连续视频，测试片段由抽帧图片重建，帧间不连续、角度噪声大。此外，原始数据集按单图'
        '随机划分，同一段视频的相邻帧跨越训练集与验证集，直接沿用会造成评估虚高。')

    R.h2('1.4 本文主要工作')
    R.bullet('（1）构建“YOLO11n 水平框检测 + YOLO11n-OBB 旋转框 + 头部裁剪关键点回归”的多模型感知方案。')
    R.bullet('（2）按三个视频家族重新划分数据集以消除帧级泄漏，完成类别重映射、标注转换与数据增强。')
    R.bullet('（3）设计基于相似变换的法兰四点固定编号与孔位映射方法，结合卡尔曼滤波、观测帧闸门与时序平滑得到操作序列，并按对角规则判定。')
    R.bullet('（4）实现端到端视频推理与可视化程序，并完成模型规模、分辨率、TTA、同域微调与接触门控等对比实验。')

    # ================================================================== #
    # 二、模型的选择
    # ================================================================== #
    R.h1('二、模型的选择')
    R.p('本任务既需要逐帧准确定位，又需要跨帧时序推理。考虑到数据规模较小（检测训练集 487 张、OBB 训练集 380 张）、'
        '目标尺寸小且需要接近实时的速度，本文没有采用端到端视频大模型，而是选择“轻量检测模型 + 几何规则”的'
        '模块化方案。')

    R.h2('2.1 整体选型思路')
    R.p('感知部分选用 YOLO11 [1,2]：它是单阶段检测器，一次前向即可输出类别与位置，且在同一框架下提供检测、'
        '旋转框（OBB）与姿态关键点等多种任务头。规模选用 n（nano）版本，其参数量约 2.6M、计算量约 6.5 GFLOPs，'
        '在小样本和实时性上都更合适；后文对比实验也验证了 s 版本在独立测试族上反而明显变差。旋转目标使用 '
        'YOLO11n-OBB；钳口位置先尝试全图 YOLO11n-pose [6]，后改为头部裁剪块上的 ResNet18 [7] 关键点回归；'
        '时序部分引入卡尔曼滤波 [8] 做短时跟踪，并借鉴 SORT [9] 与 ByteTrack [10] 的预测桥接与观测过滤思想。'
        '这种“检测模型负责看见、几何与时序负责判断”的分工降低了复杂度，也使各环节错误可单独分析；模型评估与'
        '防过拟合原则参考了文献[15,16]，目标检测两条主要路线可参见文献[1,3,14]。')

    R.h2('2.2 YOLO11n 检测模型')
    R.p('YOLO11n 采用无锚框结构，检测头为解耦的分类与回归分支。训练总损失由边框回归损失、分类损失与分布式焦点'
        '损失（DFL）[4] 组成：')
    R.equation(
        msub(mr('L'), mtext('total')) + mr('=') +
        msub(mr('λ'), mtext('box')) + msub(mr('L'), mtext('box')) + mr('+') +
        msub(mr('λ'), mtext('cls')) + msub(mr('L'), mtext('cls')) + mr('+') +
        msub(mr('λ'), mtext('dfl')) + msub(mr('L'), mtext('dfl')), 1)
    R.p('其中 L_box 为边界框回归损失，L_cls 为分类损失（可用交叉熵或 Focal Loss[13]），L_dfl 将边界框回归建模为'
        '离散分布并计算交叉熵。检测模型共 3 类：hand、nut、wrench。扳手整框往往把操作者的手臂一起框入，因此 '
        'wrench 类精度受标注口径影响较大，下游时序判断主要使用 OBB 输出的扳手头而非整把扳手框。')

    R.h2('2.3 YOLO11n-OBB 旋转目标检测')
    R.p('旋转框用中心点、宽高与角度表示目标：')
    R.equation(
        mdel(msub(mr('x'), mtext('c')) + mr(', ') + msub(mr('y'), mtext('c')) + mr(', w, h, θ')) +
        mr(',   θ ∈ [−π/2, 0)'), 2)
    R.p('YOLO11-OBB 输出旋转框的四个角点并以旋转 IoU 评价，其数据格式与 DOTA 等遥感旋转框数据集 [5] 一致。'
        '本文 OBB 数据集包含两类：wrench_head 为扳手头（钳口端面）旋转框，valve_dot 为法兰四角小定位点的旋转框。'
        'valve_dot 并非实际螺母，而是用于建立法兰坐标系与螺母编号的稳定几何锚点，实际操作位置由扳手头中心在'
        '法兰坐标系中的位置确定。相比水平框，OBB 可同时提供扳手头的位置、尺度与朝向，对近圆形小点的定位也更稳定。')

    R.h2('2.4 钳口关键点模型')
    R.p('为判断钳口是否真正套在螺母上，需要钳口关键点：每个扳手头定义钳口两尖 tip1、tip2 与内部参考点 center '
        '（图4）。评价指标 PCK 定义为：')
    R.equation(
        mr('PCK@α =') + mfrac(mr('1'), mr('N')) +
        mnary(mr('i=1'), mr('N'),
              mr('1') + mdel(mfrac(
                  msub(mdel(msub(mr('p'), mtext('i')) + mr('−') + msub(mr('g'), mtext('i')), '‖', '‖'),
                       mtext('2')),
                  msub(mr('d'), mtext('i'))) + mr('≤ α'), '[', ']')),
        3)
    R.p('其中 N 为关键点总数，d_i 为归一化因子（取扳手头外接框对角线），α 取 0.05 与 0.1。本文比较两种实现：'
        '全图 YOLO11n-pose（关键点形状 3×3，翻转时交换左右尖点）与两阶段裁剪回归——先用头部 OBB 框外扩 25% '
        '裁剪并缩放到 192×192，再由 ResNet18 回归 3 个点的坐标，损失采用加权 SmoothL1：')
    R.equation(
        msub(mr('L'), mtext('kpt')) + mr('=') + mfrac(mr('1'), mr('M')) +
        mnary(mr('m=1'), mr('M'),
              msub(mr('w'), mtext('m')) + mr('·SmoothL1') +
              mdel(msub(mr('p'), mtext('m')) + mr('−') + msub(macc(mr('p')), mtext('m')))) +
        mr(',   ') + msub(mr('w'), mtext('tip')) + mr('=2, ') + msub(mr('w'), mtext('center')) + mr('=1'),
        4)
    R.p('其中两个尖点的权重 w=2，中心点权重 w=1。裁剪后头部被放大到接近整图，网络只关注局部几何，可显著提高'
        '尖点精度。')

    R.h2('2.5 卡尔曼滤波跟踪')
    R.p('卡尔曼滤波 [8] 用线性状态空间模型描述目标运动：')
    R.equation(
        msub(mr('x'), mr('k')) + mr('=') + mr('F') + msub(mr('x'), mr('k−1')) + mr('+') + msub(mr('w'), mr('k')) +
        mr(',   ') + msub(mr('z'), mr('k')) + mr('=') + mr('H') + msub(mr('x'), mr('k')) + mr('+') + msub(mr('v'), mr('k')),
        5)
    R.p('其中 F 为状态转移矩阵，H 为观测矩阵，w_k、v_k 为过程与观测噪声。增益与状态更新为：')
    R.equation(
        msub(mr('K'), mr('k')) + mr('=') + msubsup(mr('P'), mr('k'), mr('−')) + msup(mr('H'), mr('T')) +
        msup(mdel(mr('H') + msubsup(mr('P'), mr('k'), mr('−')) + msup(mr('H'), mr('T')) + mr('+R')), mr('−1')) +
        mr(',   ') + msub(macc(mr('x')), mr('k')) + mr('=') + msubsup(macc(mr('x')), mr('k'), mr('−')) +
        mr('+') + msub(mr('K'), mr('k')) + mdel(msub(mr('z'), mr('k')) + mr('−H') + msubsup(macc(mr('x')), mr('k'), mr('−'))),
        6)
    R.p('本文对每个法兰点和扳手头维护恒速点滤波器 PointKF（状态 [x, y, v_x, v_y]），对扳手头轴向维护角度滤波器 '
        'AngleKF（状态 [θ, ω]）。遮挡导致检测缺失时由滤波器预测位置并放大协方差，连续缺失超限则标记丢失。')
    R.p('它在这里不用于长时身份关联，而是作为短时“桥接”工具，使遮挡期间法兰四边形与头部轨迹不中断。')

    R.h2('2.6 评价指标与几何判定规则')
    R.p('检测结果采用精确率 P、召回率 R、AP 与 mAP 评价：')
    R.equation(
        mr('P=') + mfrac(mr('TP'), mr('TP+FP')) + mr(',   R=') + mfrac(mr('TP'), mr('TP+FN')) +
        mr(',   AP=') + mnary(mr('0'), mr('1'), mr('P') + mdel(mr('R')) + mr('dR'), '∫') +
        mr(',   mAP=') + mfrac(mr('1'), mr('C')) +
        mnary(mr('c=1'), mr('C'), msub(mr('AP'), mr('c'))),
        7)
    R.p('检测以 IoU≥0.5 为匹配阈值报告 mAP@0.5，并同时报告 IoU 从 0.5 到 0.95、步长 0.05 的 mAP@0.5:0.95。'
        '为消除阀体平移、旋转与尺度变化，将四个法兰定位点按相似变换映射到单位正方形规范坐标：')
    R.equation(
        msup(mr('p'), mr('′')) + mr('=') + mr('s') + mr('R') + mr('p') + mr('+') + mr('t') + mr(',   ') +
        mr('R=') + mdel(
            '<m:m><m:mPr><m:mcs><m:mc><m:mcPr><m:count m:val="2"/><m:mcJc m:val="center"/></m:mcPr></m:mc></m:mcs></m:mPr>'
            '<m:mr><m:e>' + mtext('cos θ') + '</m:e><m:e>' + mtext('−sin θ') + '</m:e></m:mr>'
            '<m:mr><m:e>' + mtext('sin θ') + '</m:e><m:e>' + mtext('cos θ') + '</m:e></m:mr></m:m>',
            '[', ']'),
        8)
    R.p('其中 s、R、t 分别为尺度、旋转矩阵与平移向量，规范正方形四顶点按顺时针为 c_1=(0,0)、c_2=(1,0)、'
        'c_3=(1,1)、c_4=(0,1)。把扳手头中心 q 映射到规范坐标后，取最近顶点为当前螺母编号：')
    norm_expr = msub(
        mdel(mr('π') + mdel(mr('q')) + mr('−') + msub(mr('c'), mr('k')), '‖', '‖'), mr('2'))
    R.equation(
        msup(mr('k'), mr('∗')) + mr('=arg') + msub(mr('min'), mr('k')) + norm_expr, 9)
    R.p('相邻孔位的规范距离为 1，对角孔位为 √2≈1.414。判定时检查首次操作序列相邻两项是否为对角对，即 '
        '(1,3) 与 (2,4)：完整序列要求前两颗与后两颗分别构成两组不同的对角对，例如 [4,2,3,1] 正确，而 [4,3,2,1] '
        '首对 4–3 相邻，判定为错误。四颗螺母的 24 种全排列中合法序列共 8 种。')

    # ================================================================== #
    # 三、任务设计
    # ================================================================== #
    R.h1('三、任务设计（包括设计思路，训练/测试过程、实现代码及实验结果）')
    R.h2('3.1 数据准备与防泄漏划分')
    R.p('原始数据来自 Roboflow 的 MechAssist 螺母对角拧紧数据集，共 881 张有标注图片、7663 个标注框、11 个类别；'
        '另有 13 张文件名带“副本”的无标签图片已在预处理时剔除。按文件名与分辨率分析，数据来自三个视频家族：'
        '1080p 无 M 后缀的 frame_N（487 张）、1080p 带 M 后缀的 frame_N_M（210 张）和 720p 带 M 后缀的 '
        'frame_N_M（184 张）。原始 Roboflow 划分把同一家族拆散到 train/valid/test 中，相邻抽帧高度相似（约 1782 '
        '对图片的 dHash 距离≤2），会造成模型在验证集上“见过”测试帧。为此本文按视频家族整体重新划分：train 取 '
        '1080p 无 M 家族，val 取 1080p 带 M 家族，test 取 720p 家族，测试集来自不同相机与分辨率，更接近真实域外评估。')
    R.table('表1  数据集划分与规模',
            ['数据集', '类别', 'train', 'val', 'test', '说明'],
            [['检测', 'hand / nut / wrench', '487', '210', '184', '图像数；原 11 类重映射'],
             ['OBB', 'wrench_head / valve_dot', '380', '167', '156', '703 个 JSON；test 28 帧无标注'],
             ['关键点', 'tip1 / tip2 / center', '370', '167', '152', '实例 523 / 494 / 205']],
            widths=[1.5, 4.0, 1.2, 1.2, 1.2, 5.55], font_size=9)
    R.p('检测集由原 11 类重映射为 hand（原 0）、nut（原 1）、wrench（原 10）三类。OBB 集由 703 张 labelme JSON '
        '转换而来，共 1276 个 wrench_head 与 2326 个 valve_dot 实例；测试族中 28 帧无 OBB 标注，故 OBB 测试集为 156 '
        '张。关键点集来自 711 个 JSON、1222 个完整头部实例，每头含 tip1/tip2/center 三点；原始标注中 tip1/tip2 '
        '顺序不一致（两种顺序分别约 787 次与 435 次），转换时按“钳口内侧方向”自动统一。数据统计显示：nut 中位'
        '尺寸约 29×28 像素（76.5% 小于 32 像素），wrench_head 约 53×50 像素，valve_dot 约 17×17 像素且全部小于 '
        '32 像素。这组统计直接决定了选用 1280 输入与裁剪关键点方案。')

    R.h2('3.2 预处理与数据增强')
    R.p('图片以 NTFS 硬链接方式组织到 task4/data 下，路径全为英文以规避中文路径问题。检测与 OBB 输入统一为 '
        '1280×1280、batch 为 4，沿用 YOLO 默认增强（mosaic、HSV 扰动、尺度变化、水平翻转等）。关键点裁剪回归输入 '
        '192×192，训练时施加旋转 ±12°、缩放 0.9~1.1、平移 ±8 像素、水平翻转（同时交换 tip1/tip2）与亮度/对比度'
        '扰动。所有模型随机种子为 0。同域适配时从目标相机 720p 视频取 clipA（OBB 25 帧、检测 32 帧、关键点 25 帧）'
        '加入训练，clipB（OBB 131 帧、检测 152 帧）完全留出测试。')

    R.h2('3.3 训练配置与训练过程')
    R.p('实验环境为 RTX 4060 8GB 显卡、Python 3.13、PyTorch 2.14（CUDA 12.6）、Ultralytics 8.4.191。模型均从'
        '官方预训练权重初始化，主要配置如表2。')
    R.table('表2  各模型的训练配置',
            ['模型', '任务/输出', '输入', '批', '轮数/早停', '关键参数'],
            [['YOLO11n', '检测：hand/nut/wrench', '1280', '4', '59 轮早停（best 29）', '默认增强，patience=30'],
             ['YOLO11n-OBB', '旋转框：wrench_head/valve_dot', '1280', '4', '57 轮早停（best 27）', '默认增强，patience=30'],
             ['YOLO11n-pose', '关键点：3 点×3', '1280', '4', '51 轮早停（best 23）', 'freeze=10，lr0=1e-3'],
             ['ResNet18', '裁剪回归：3 点×2', '192', '32', '由脚本参数控制', 'AdamW，lr=3e-4，余弦退火'],
             ['同域适配', '检测/OBB/pose/裁剪', '同上', '4/32', '固定 30 轮（取 last）', 'freeze=10，lr0=5e-4']],
            widths=[2.6, 3.4, 1.1, 0.95, 3.2, 3.4], font_size=8.5)
    R.p('图2 为检测、OBB 与 pose 模型在验证集上的训练曲线。检测模型在 59 轮早停（验证集最优第 29 轮），OBB 在 '
        '57 轮早停（最优第 27 轮），pose 在 51 轮早停（最优第 23 轮）。曲线在第 10~20 轮后进入波动平台，后期验证'
        '指标提升有限而训练损失继续下降，已出现过拟合迹象。')
    R.figure('curves.png', 10.2, '图2  检测、OBB（左）与 YOLO11n-pose（右）在验证集上的训练曲线')

    R.h2('3.4 视频推理流程与时空约束设计')
    R.p('端到端推理程序按“感知层—时序层—决策层”三层流水线处理（图3）。')
    R.figure('flow.png', 13.0, '图3  系统总体框架：感知层、时序层与决策层')
    R.p('（1）法兰四点初始化与固定编号。当同一帧检测到四个 valve_dot 且扳手头位于法兰附近时才初始化法兰四边形：'
        '四点绕质心按极角顺时针排序，取最上方（y 最小，其次 x 最小）的点为 1 号。为排除桌面散件干扰，加入几何约束：'
        '边长不超过画面短边的 35%、长宽比不超过 1.8、面积不超过画面的 10%，且四边形中心须在扳手头中心 1.2 倍最大'
        '边长内。初始化后每帧用追踪到的四点更新编号，阀体平移旋转不改变编号。')
    R.p('（2）遮挡点重构与头部映射。手部遮住一两个法兰点时，先由点滤波器预测缺失点，再由其余可见点的相似变换把'
        '规范顶点逆变换回图像坐标，补全四边形。扳手头中心经相似变换映射到规范坐标，最近顶点即为当前螺母；规范'
        '距离超过阈值（0.35~0.45）时视为不在孔位上。同一帧出现两个扳手头时，优先用整把扳手框配对“作业头—另一头”，'
        '整框缺失时退化为选择最近的两个头部配对。')
    R.p('（3）时序平滑与观测帧闸门。逐帧编号先做窗口为 5 的多数值滤波，填补长度不超过 6 帧的同类空档，再按连续'
        '相同编号切分为操作段并剔除长度小于 2 帧的段。为抑制“扳手悬空在螺母上方”被误记为操作，本文提出观测帧'
        '闸门：一段操作须满足')
    R.equation(
        msub(mr('n'), mtext('obs')) + mdel(mr('r')) + mr('≥2,   ') +
        mfrac(msub(mr('n'), mtext('obs')) + mdel(mr('r')), mr('n') + mdel(mr('r'))) + mr('≥0.25'),
        10)
    R.p('其中 n_obs(r) 为操作段内真实检测到扳手头的帧数，n(r) 为段总帧数；完全依靠卡尔曼预测的段直接丢弃。每个'
        '螺母只记录第一次有效操作得到首次序列，同时保留完整操作日志用于分析重复操作。程序还累计咬合期间的扳手'
        '轴向角变化（剔除相邻帧跳变超过 60° 的步长），累计绝对值≥8° 时给出 CW/CCW 方向与一致性；由于稀疏帧角度'
        '噪声大，默认只作辅助信息，可用 --require-turn 开启硬门槛。')
    R.p('（4）结果输出与可视化。每帧绘制法兰点与螺母编号、扳手头旋转框、手部检测框、当前操作段标签（如 RUN N2 '
        'CCW -79deg），并在画面角落输出 sequence、pair dist 与 verdict，写出带框 MP4、CSV 与 JSON。')

    R.h2('3.5 接触门控与鲁棒性设计')
    R.p('为区分“悬空”与“咬合”，在裁剪关键点基础上设计了接触几何门控：把 tip1、tip2、center 映射到规范坐标后，'
        '以两尖连线为钳口开口线，计算孔位在开口线上的投影参数 t、孔位到中心的距离 d_cen、到开口线的横向距离 lat '
        '及沿钳口内方向的深度 depth。当 0≤t≤1、d_cen 与 lat 不超过阈值且深度合理时判定为接触。严格模式'
        '（--no-contact-fallback）在关键点缺失或未通过判据时直接拒绝该帧，回退模式则保留原观测。图4 为钳口三点'
        '定义示例。此外还实现了 valve_dot 漏检时用四个螺母中心回退初始化法兰四边形的 --dot-fallback 开关。')
    R.figure('keypoints.jpg', 6.3, '图4  钳口关键点定义：tip1、tip2 为两尖端，center 为钳口内部参考点')

    R.h2('3.6 主要实现代码')
    R.p('工程代码位于 task4/src：geometry.py 实现四点排序、相似变换与对角规则，kalman.py 与 tracking.py 实现'
        '点/角度滤波器与目标跟踪，event_logic.py 负责平滑分段与观测帧闸门，contact.py 与 crop_kpt.py 实现接触几何'
        '与裁剪关键点网络，pipeline.py 串联整个流程。下面摘录核心函数。')
    R.code('代码1  法兰四点排序与规范坐标映射（src/geometry.py，节选）', '''
CANONICAL = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])  # 规范正方形（顺时针）
DIAGONAL_PAIRS = {(0, 2), (1, 3)}                              # (1,3)、(2,4)，0 基

def order_quad(points):
    """屏幕坐标系下按顺时针排序四点，并从最上方的点开始编号 1~4。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])  # y 向下，角度顺时针递增
    pts = pts[np.argsort(ang)]
    k = int(np.lexsort((pts[:, 0], pts[:, 1]))[0])        # 最上方（y 最小）
    return np.roll(pts, -k, axis=0)

def canonical_position(point, quad):
    """最小二乘相似变换 dst ≈ s·R·src + t，把图像点映射到规范正方形。"""
    mu_s, mu_d = quad.mean(0), CANONICAL.mean(0)
    a, b = quad - mu_s, CANONICAL - mu_d
    zs, zd = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    c = np.sum(zd * np.conj(zs)) / max(np.sum(a ** 2), 1e-9)
    A = np.array([[c.real, -c.imag], [c.imag, c.real]])
    return (np.asarray(point) @ A.T) + (mu_d - A @ mu_s)
''')
    R.code('代码2  对角规则判定（src/geometry.py）', '''
def check_sequence(seq):
    """对角规则：前两颗构成一组对角，后两颗构成另一组对角。"""
    seq = [int(x) for x in seq if x is not None]
    if len(seq) < 2 or len(set(seq)) != len(seq):
        return dict(ok=False, reason='invalid or too short', complete=False)
    if len(seq) == 2:
        ok = is_diagonal_pair(seq[0], seq[1])
        return dict(ok=ok, reason='' if ok else 'first pair not diagonal',
                    complete=False)
    ok1 = is_diagonal_pair(seq[0], seq[1])
    ok2 = is_diagonal_pair(seq[2], seq[3]) if len(seq) == 4 else False
    ok = ok1 and ok2 and {seq[0], seq[1]} != {seq[2], seq[3]}
    reason = '' if ok else ('first pair not diagonal' if not ok1 else
                            'second pair not diagonal' if not ok2 else 'same pair')
    return dict(ok=ok, reason=reason, complete=True)
''')
    R.code('代码3  时序平滑、观测帧闸门与首次序列（src/event_logic.py，节选）', '''
def extract(labels, axes, config, observed=None):
    labels = mode_filter(labels, config.smooth_window)  # 多数值滤波去抖
    labels = fill_gaps(labels, config.max_gap)          # 填补同类短空档
    runs = []
    for a, b, k in run_lengths(labels):
        frames = b - a + 1
        if frames < config.min_frames:
            continue
        obs_n = frames if observed is None else int(sum(observed[a:b + 1]))
        if obs_n < config.min_observed or obs_n / frames < config.min_obs_ratio:
            continue                       # 观测帧闸门：丢弃纯 KF 预测段
        stats = direction_stats(axes, a, b, config.max_step_deg)
        runs.append(dict(start=a, end=b, frames=frames, observed=obs_n,
                         nut=int(k), **stats))
    first = list(dict.fromkeys(r['nut'] for r in runs))   # 每颗螺母只记首次
    return dict(runs=runs, sequence=first, verdict=check_sequence(first))
''')
    R.code('代码4  裁剪关键点加权 SmoothL1 损失（scripts/33_train_crop_kpt.py）', '''
def weighted_loss(pred, target, beta=0.02):
    # pred/target 为 192x192 裁剪内的归一化坐标；两尖权重 2，中心权重 1
    w = torch.tensor([2.0, 2.0, 2.0, 2.0, 1.0, 1.0], device=pred.device)
    d = (pred - target) * w
    return nn.functional.smooth_l1_loss(d, torch.zeros_like(d), beta=beta)
''')

    R.h2('3.7 训练、推理与评估命令')
    R.p('数据准备、训练与视频推理均可通过命令行复现；PyCharm 中可直接运行 run_in_pycharm.py（--adapted 使用同域'
        '微调权重，--contact-strict 启用严格接触门控）。')
    R.code('代码5  主要运行命令', '''
python -I scripts/03_train.py --task detect --imgsz 1280 --epochs 100 --batch 4
python -I scripts/03_train.py --task obb    --imgsz 1280 --epochs 100 --batch 4
python -I scripts/06_infer.py --video data/videos/test_720_clipB_part1.mp4 \\
  --detect runs/detect_adapt_cmp/weights/last.pt \\
  --obb runs/obb_adapt_cmp/weights/last.pt \\
  --crop-kpt runs/crop_kpt_adapt/weights/last.pt \\
  --contact-gate --no-contact-fallback
''')

    # ================================================================== #
    # 四、分类结果分析
    # ================================================================== #
    R.h1('四、分类结果分析')
    R.p('本章按“检测与 OBB → 关键点 → 端到端序列 → 同域适配 → 对比实验 → 失败案例”报告结果。除特别说明外，'
        '指标均在未参与训练和选模的独立 720p 测试族上统计。')

    R.h2('4.1 检测与旋转框结果')
    R.p('表3 为零样本检测模型与 OBB 模型在独立测试族上的整体指标与分类别 AP@0.5。')
    R.table('表3  独立测试族上的检测与旋转框结果',
            ['模型', 'P', 'R', 'mAP@0.5', 'mAP@0.5:0.95', '分类别 AP@0.5'],
            [['YOLO11n 检测', '0.730', '0.783', '0.812', '0.447', 'nut 0.937 / hand 0.907 / wrench 0.592'],
             ['YOLO11n-OBB', '0.906', '0.814', '0.856', '0.642', 'wrench_head 0.852 / valve_dot 0.860']],
            widths=[2.6, 1.15, 1.15, 1.9, 2.3, 5.55], font_size=8.5)
    R.p('OBB 模型整体优于水平框检测：mAP@0.5 高 0.044，mAP@0.5:0.95 高 0.195，P 达到 0.906。原因一是 OBB 仅两类'
        '目标且背景更干净，旋转框对小定位点贴合更紧；二是检测模型的 wrench 类必须框住整把扳手，常与手臂粘连，'
        '标注口径不一导致 AP 偏低（0.592），而 nut 与 hand 分别为 0.937 与 0.907。下游真正使用的是 OBB 输出的'
        '扳手头：不使用整把扳手框的消融中，流水线通过“最近两个头部”回退配对，序列仍为 [4,2,3,1]、帧一致率仍为 '
        '0.936；由于课程要求基础类别包含 wrench 与 nut，检测模型仍保留 wrench 类。')

    R.h2('4.2 钳口关键点结果')
    R.p('表4 对比了全图 YOLO11n-pose 与头部裁剪 ResNet18 的 PCK。')
    R.table('表4  钳口关键点 PCK 对比',
            ['模型', '测试集', 'PCK@0.05', 'PCK@0.1', '中位误差', 'tip1 / tip2 / center @0.1'],
            [['pose_1280', '720p test', '0.330', '0.735', '0.068', '0.658 / 0.674 / 0.874'],
             ['crop_kpt', '720p test', '0.769', '0.911', '0.026', '0.888 / 0.893 / 0.951'],
             ['pose_adapt', 'clipB', '0.712', '0.905', '0.034', '0.899 / 0.868 / 0.949'],
             ['crop_kpt_adapt', 'clipB', '0.876', '0.957', '0.021', '0.944 / 0.944 / 0.983']],
            widths=[2.6, 1.7, 1.8, 1.8, 1.7, 5.05], font_size=8.5)
    R.p('裁剪回归在两个测试集上都大幅领先全图 pose：跨相机条件下 PCK@0.05 由 0.330 提高到 0.769，PCK@0.1 由 '
        '0.735 提高到 0.911，中位误差由 6.8% 降至 2.6%；同相机微调后 PCK@0.1 达到 0.957，其中钳口中心 0.983、'
        '两个尖点均为 0.944。原因是扳手头在全图中仅几十像素，pose 模型难以同时定位头部与细小钳口；裁剪后输入固定'
        '为 192×192，头部被放大数倍，网络只关注局部回归。中心点位于钳口内部、纹理更稳定，因此始终优于尖点。裁剪'
        '模型的局限是依赖头部 OBB 框，漏检时可由 pose 或接触回退兜底。')

    R.h2('4.3 端到端序列判定结果')
    R.p('表5 与图5 给出端到端结果。零样本模型在 part1 上已输出正确的 [4,2,3,1]，但 60 帧中有 11 帧未检测到'
        '扳手头；同域适配后无头部帧降为 0，逐帧一致率由 0.936 提升到 0.981。clipB 上无头部帧由 33 降到 10，'
        '帧一致率由 0.953 升到 0.986。')
    R.table('表5  端到端序列判定结果',
            ['视频片段', '配置', '真值序列', '预测序列', '判定', '帧一致率', '无头部帧'],
            [['part1（60 帧）', '零样本', '[4,2,3,1]', '[4,2,3,1]', 'OK', '0.936', '11'],
             ['part1（60 帧）', '同域适配', '[4,2,3,1]', '[4,2,3,1]', 'OK', '0.981', '0'],
             ['clipB', '零样本', '[4,2,3,1]', '[4,2,3,1]', 'OK', '0.953', '33'],
             ['clipB', '同域适配', '[4,2,3,1]', '[4,2,3,1]', 'OK', '0.986', '10'],
             ['构造正确视频', '同域适配', '[4,2,3,1]', '[4,2,3,1]', 'OK', '—', '—'],
             ['构造错误视频', '同域适配', '[4,3,2,1]', '[4,3,2,1]', 'WRONG', '—', '—'],
             ['partA（悬空）', '旧逻辑', '—', '[4,3,2]', '误报', '—', '—'],
             ['partA（悬空）', '观测帧闸门', '—', '[]', '无有效操作', '—', '—'],
             ['partA（悬空）', '适配+严格接触', '—', '[3]', '操作不足', '—', '—']],
            widths=[2.7, 2.5, 1.75, 1.75, 2.0, 1.5, 2.45], font_size=8.5)
    R.figure('final_order_sheet.jpg', 7.4,
             '图5  正确顺序（左）与构造错误顺序（右）视频的逐帧对比',
             base=OUTPUTS)
    R.p('表中错误顺序视频是把 part1 的真实操作片段重新排序构造的（交换 N2 与 N3 两段得到 [4,3,2,1]），并非真实'
        '拍摄的错误装配视频，仅用于验证判定规则：模型对其输出 [4,3,2,1] 并判 WRONG，正确对照视频输出 [4,2,3,1] '
        'OK。悬空片段 partA 在旧逻辑下被卡尔曼预测帧“补”出 [4,3,2] 三次假操作，引入观测帧闸门后降为空序列；'
        '适配模型加严格接触门控后输出 [3]、判为操作不足，没有新增假操作，该片段是否含一次真实短操作仍需人工确认。')

    R.h2('4.4 同域少样本适配分析')
    R.p('为量化跨相机域差异，本文仅用目标相机 clipA 的少量标注（OBB 25 帧、检测 32 帧）微调，clipB 的 131/152 '
        '帧完全留出；从零样本 n 权重初始化，freeze=10，初始学习率 5×10⁻⁴，固定 30 轮取最后一轮权重。结果如表6。')
    R.table('表6  目标相机 25–32 帧同域微调前后对比',
            ['模型/环节', '指标', '零样本', '同域微调', '变化'],
            [['OBB', 'mAP@0.5', '0.867', '0.948', '+0.081'],
             ['OBB', 'mAP@0.5:0.95', '0.656', '0.757', '+0.101'],
             ['检测', 'mAP@0.5', '0.829', '0.886', '+0.057'],
             ['检测', 'mAP@0.5:0.95', '0.471', '0.580', '+0.109'],
             ['端到端 part1', '帧一致率 / 无头部帧', '0.936 / 11', '0.981 / 0', '—'],
             ['端到端 clipB', '帧一致率 / 无头部帧', '0.953 / 33', '0.986 / 10', '—']],
            widths=[2.8, 3.5, 2.75, 2.85, 2.75], font_size=8.5)
    R.p('仅 25–32 帧目标域标注就带来 OBB mAP@0.5 +0.081、mAP@0.5:0.95 +0.101 的提升，超过后面所有“加大模型/'
        '加大数据”尝试；分类别上 valve_dot 提升最大（AP@0.5 +0.103），说明小定位点对成像域最敏感。全部解冻'
        '（lr=5×10⁻⁵）的 mAP@0.5 为 0.940，略低于 freeze=10 的 0.948。结合迁移学习与域适应理论 [11,12]，预训练'
        '特征存在目标域分布偏移，少量目标域样本即可把决策边界拉回目标分布，比扩充异域数据更有效。')

    R.h2('4.5 对比实验')
    R.p('为考察模型规模、输入分辨率、TTA、训练数据量的影响，在独立测试族上完成对比实验，结果如表7 与图6。')
    R.table('表7  独立测试族上的对比实验结果',
            ['配置', 'P', 'R', 'mAP@0.5', 'mAP@0.5:0.95'],
            [['检测 n @1280（基线）', '0.730', '0.782', '0.812', '0.447'],
             ['检测 n @1280 + TTA', '0.834', '0.807', '0.869', '0.530'],
             ['检测 s @1280', '0.787', '0.699', '0.758', '0.424'],
             ['检测 s @1280 + TTA', '0.868', '0.812', '0.863', '0.535'],
             ['检测 n @1536', '0.562', '0.623', '0.588', '0.218'],
             ['检测 n @1920', '0.259', '0.280', '0.170', '0.045'],
             ['OBB n @1280（基线）', '0.906', '0.814', '0.856', '0.642'],
             ['OBB s @1280', '0.723', '0.607', '0.594', '0.476'],
             ['OBB n @1280 train+val', '0.825', '0.811', '0.814', '0.654'],
             ['OBB n @1536', '0.726', '0.775', '0.735', '0.519']],
            widths=[5.25, 2.1, 2.1, 2.6, 2.6], font_size=8.5)
    R.figure('optimization.png', 10.4, '图6  模型规模、输入分辨率、TTA 与训练数据量的对比实验结果',
             base=RESULTS)
    R.p('（1）分辨率需与训练尺度匹配：1280 最佳；推理直接提高到 1536/1920 会大幅掉点（mAP@0.5 '
        '0.812→0.588→0.170），因为模型未见过该尺度的目标分布。（2）TTA 是免训练的稳定增益：检测 n 开 TTA 后 '
        'mAP@0.5 升至 0.869、mAP@0.5:0.95 升至 0.530，但序列结果不变。（3）小数据下大模型更差：YOLO11s 检测 '
        'mAP@0.5 仅 0.758，OBB s 仅 0.594，且 s OBB 在 60 帧内检测不到四个 valve_dot，加入螺母中心回退后才恢复'
        '正确序列。（4）增加异域数据无收益：OBB 训练集并入验证集（547 张）后 mAP@0.5 为 0.814、mAP@0.5:0.95 为 0.654，端到端序列'
        '反而不完整，说明瓶颈是域差异而非数据量。（5）时序参数鲁棒：置信度阈值 0.02~0.70、平滑窗口 1~11、最短'
        '停留 1~5 帧范围内主序列均保持不变。')
    R.p('推理侧消融还表明：ROI 门控与二次裁剪在近景 720p 下序列和帧一致率（0.936）均无变化，ROI 裁剪训练加硬'
        '负样本的测试 mAP@0.5 为 0.846，低于全图基线 0.856；观测帧闸门把 partA 的 [4,3,2] 降为空；整把扳手框'
        '开关不影响结果；pose 关键点下的严格接触门控会误删 partB 的 N2，换用裁剪关键点后才全部正确；相位相关的'
        '螺母旋转估计在真/假操作间重叠而不可分，未采用。')

    R.h2('4.6 失败案例与误差来源分析')
    R.p('（1）整把扳手框精度低。wrench 类 AP@0.5 仅 0.592，扳手框常把前臂一并框入，不同帧尺寸差异大，标注口径'
        '不一致。该问题影响检测 mAP，但 OBB 扳手头准确且下游不依赖整框。')
    R.p('（2）遮挡导致无头部帧。零样本在 part1 的 60 帧中有 11 帧漏检头部、clipB 有 33 帧；点滤波器和相似变换'
        '保证了轨迹连续，但长时间遮挡会使操作段观测占比低于 25% 而被闸门丢弃，从而漏记操作。同域微调后无头部帧'
        '显著减少，说明部分“遮挡”实际是跨域漏检。')
    R.p('（3）悬空与咬合难区分。partA 中扳手停在螺母上方但头部仍可检测，单靠观测帧闸门无法完全排除；相位相关'
        '估计的螺母旋转量在真实与悬空操作间重叠（例如 0.45° 与 48.09° 同时出现在两类样本中），无法作为判据。'
        '严格接触门控在 partA 上仍输出 [3]，说明困难悬空样本仍不足。')
    R.p('（4）其它局限。720p 视频由稀疏抽帧重建，角度与速度噪声大；错误顺序视频为人工构造；独立视频片段数量'
        '有限；额外训练的 valve_body/valve_cover 锚点检测器在 720 测试族上 mAP@0.5 仅 0.006，未启用。')

    R.h2('4.7 影响因素小结')
    R.p('按重要性排序：（1）相机域差异——同域 25 帧微调（mAP@0.5 +0.081）的收益大于任何模型规模或数据量调整；'
        '（2）小目标分辨率——valve_dot 仅约 17 像素，输入 1280 且不能随意提高推理分辨率；（3）遮挡与观测质量——'
        '观测帧比例决定操作段能否保留；（4）模型规模需与数据量匹配，小数据下 n 优于 s；（5）时序参数在合理范围内'
        '不敏感，感知质量才决定序列；（6）最终指标应是序列完全一致与逐帧一致率，而非单纯的 mAP。')

    # ================================================================== #
    # 五、心得
    # ================================================================== #
    R.h1('五、心得')
    R.p('本次大作业从数据整理、标注转换、模型训练到视频推理与规则判定，完整走通了一个计算机视觉项目。相比单纯'
        '调用现成检测模型，我在以下方面收获更大。')
    R.p('第一，数据划分比调参更重要。最初沿用 Roboflow 划分时验证集 mAP 看起来很高，但分析文件名后发现同一段'
        '视频的相邻抽帧被随机分到了训练集和验证集，模型实际上在“背”见过的画面。按视频家族重新划分后指标下降，'
        '却更接近真实情况；“模型 s 反而更差”“加数据无收益”等结论只有在无泄漏划分下才能得到正确解释。')
    R.p('第二，要尊重数据统计而非凭直觉选模型。valve_dot 仅约 17 像素，据此选择 1280 输入与 OBB；全图 pose 的 '
        'PCK@0.1 只有 0.735 时，我没有继续加大网络，而是回到“头部在整图中太小”这一事实，改为“先检测头部再裁剪'
        '回归”，PCK@0.1 提升到 0.911。')
    R.p('第三，系统性能由短板决定，且要允许负结果。卡尔曼滤波、观测帧闸门、ROI 裁剪、接触门控中，有的有效（观测'
        '闸门清除了悬空片段假操作），有的没有收益（ROI 裁剪、相位相关旋转估计）。如实记录负结果并分析原因，比把'
        '每个模块都写成“有效”更有价值。')
    R.p('第四，评价指标必须贴合任务。检测 mAP 只是中间指标，最终关心的是操作序列是否正确，因此我增加了序列完全'
        '一致、逐帧一致率、无头部帧比例等指标，并用错误顺序视频做端到端验证；mAP 的提升不一定改变序列，两者需要'
        '同时报告。')
    R.p('不足与展望：测试视频由稀疏抽帧重建，错误顺序样本为人工拼接，悬空与咬合仍未彻底解决，独立视频样本量较少。'
        '下一步希望获得真实连续视频与更多困难样本，在 30fps 连续帧上用光流或特征跟踪估计扳手转角与螺母旋转，尝试'
        '钳口分割或关键点热力图提高尖点精度，并部署为 ONNX/TensorRT 验证实时性；不同孔数的法兰还需把固定四点布局'
        '扩展为可配置的圆形或 N 孔布局。')

    # ================================================================== #
    # 参考文献
    # ================================================================== #
    R.h1('参考文献')
    refs = [
        'Redmon J, Divvala S, Girshick R, et al. You Only Look Once: Unified, Real-Time Object Detection[C]//CVPR. 2016: 779-788.',
        'Jocher G, Qiu J. Ultralytics YOLO11[CP/OL]. 2024. https://github.com/ultralytics/ultralytics.',
        'Wang C Y, Bochkovskiy A, Liao H Y M. YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors[C]//CVPR. 2023: 7464-7475.',
        'Li X, Wang W, Wu L, et al. Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection[C]//NeurIPS. 2020.',
        'Xia G S, Bai X, Ding J, et al. DOTA: A Large-Scale Dataset for Object Detection in Aerial Images[C]//CVPR. 2018: 3974-3983.',
        'Sun K, Xiao B, Liu D, et al. Deep High-Resolution Representation Learning for Visual Recognition[J]. IEEE TPAMI, 2020, 43(10): 3349-3364.',
        'He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]//CVPR. 2016: 770-778.',
        'Kalman R E. A New Approach to Linear Filtering and Prediction Problems[J]. Journal of Basic Engineering, 1960, 82(1): 35-45.',
        'Bewley A, Ge Z, Ott L, et al. Simple Online and Realtime Tracking[C]//ICIP. 2016: 3464-3468.',
        'Zhang Y, Sun P, Jiang Y, et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box[C]//ECCV. 2022: 1-21.',
        'Pan S J, Yang Q. A Survey on Transfer Learning[J]. IEEE TKDE, 2010, 22(10): 1345-1359.',
        'Ben-David S, Blitzer J, Crammer K, et al. A Theory of Learning from Different Domains[J]. Machine Learning, 2010, 79(1-2): 151-175.',
        'Lin T Y, Goyal P, Girshick R, et al. Focal Loss for Dense Object Detection[C]//ICCV. 2017: 2980-2988.',
        'Ren S, He K, Girshick R, et al. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks[J]. IEEE TPAMI, 2017, 39(6): 1137-1149.',
        '周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.',
        '邱锡鹏. 神经网络与深度学习[M]. 北京: 机械工业出版社, 2020.',
    ]
    for i, ref_text in enumerate(refs, 1):
        p = doc.add_paragraph(style='RefItem')
        r = p.add_run(f'[{i}]  {ref_text}')
        set_run_font(r, BODY_FONT, 9.5, en=EN_FONT)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print('saved:', OUT)


if __name__ == '__main__':
    build()
