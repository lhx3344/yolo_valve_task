# -*- coding: utf-8 -*-
"""Build the task-4 defense PPT."""
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

ROOT = r'D:/task_yolo/task4'
ASSETS = os.path.join(ROOT, 'ppt_assets_coffee')
OUT = os.path.join(ROOT, '任务四_螺母对角拧紧_答辩PPT_Coffee模板版.pptx')
TEMPLATE = os.path.join(ROOT, 'Title Lor.pptx')

DARK = RGBColor(0x4E, 0x3B, 0x30)
BLUE = RGBColor(0xB5, 0x4C, 0x2D)
ORANGE = RGBColor(0xCC, 0x83, 0x0E)
GREEN = RGBColor(0x99, 0x57, 0x0C)
GRAY = RGBColor(0x4E, 0x3B, 0x30)
MUTED = RGBColor(0xA1, 0x95, 0x74)
LIGHT = RGBColor(0xEA, 0xDC, 0xC4)
WHITE = RGBColor(0xF4, 0xEE, 0xDC)
CREAM = RGBColor(0xF4, 0xEE, 0xDC)
GRID = RGBColor(0xD8, 0xC8, 0xB0)
FONT = 'Microsoft YaHei'


def set_font(run, size=18, bold=False, color=GRAY):
    run.font.name = 'Goudy Old Style'
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = rPr.makeelement(qn('a:ea'), {})
        rPr.append(ea)
    ea.set('typeface', FONT)


def add_text(slide, left, top, width, height, text, size=18, bold=False,
             color=GRAY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_font(r, size, bold, color)
    return box


def add_bullets(slide, left, top, width, height, items, size=17, color=GRAY, spacing=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(spacing)
        bullet = '• ' if level == 0 else '– '
        r = p.add_run()
        r.text = bullet + text
        set_font(r, size if level == 0 else size - 2, level == 0,
                 color if level == 0 else GRAY)
    return box


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def remove_all_slides(prs):
    xml_slides = prs.slides._sldIdLst
    for sld in list(xml_slides):
        rId = sld.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        prs.part.drop_rel(rId)
        xml_slides.remove(sld)


def clear_placeholders(slide):
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)


def set_bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def set_alpha(shape, alpha=0.55):
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK
    spPr = shape._element.spPr
    solid = spPr.find(qn('a:solidFill'))
    a = solid.makeelement(qn('a:alpha'), {'val': str(int(alpha * 100000))})
    solid.append(a)


def base_slide(prs, title, section='', page=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    clear_placeholders(slide)
    set_bg(slide, CREAM)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()
    add_text(slide, 0.55, 0.26, 12.2, 0.55, title, 26, True, DARK)
    if section:
        add_text(slide, 0.58, 0.80, 11.5, 0.35, section, 12, False, MUTED)
        rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.58), Inches(1.17),
                                      Inches(12.1), Emu(9525))
        rule.fill.solid(); rule.fill.fore_color.rgb = GRID; rule.line.fill.background()
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.05),
                                  Inches(12.2), Emu(9525))
    line.fill.solid(); line.fill.fore_color.rgb = GRID; line.line.fill.background()
    add_text(slide, 0.55, 7.10, 8.0, 0.28, '机器学习课程考核 · 任务四  螺母对角拧紧顺序检测',
             9, False, MUTED)
    if page is not None:
        add_text(slide, 12.2, 7.10, 0.6, 0.28, str(page), 10, True, BLUE, PP_ALIGN.RIGHT)
    return slide


def add_picture(slide, name, left, top, width=None, height=None, border=True):
    path = os.path.join(ASSETS, name)
    if not os.path.exists(path):
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    if width is not None and height is None:
        height = width * ih / iw
    elif height is not None and width is None:
        width = height * iw / ih
    if border:
        rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                      Inches(left - 0.04), Inches(top - 0.04),
                                      Inches(width + 0.08), Inches(height + 0.08))
        rect.fill.solid(); rect.fill.fore_color.rgb = CREAM
        rect.line.color.rgb = GRID; rect.line.width = Pt(0.75)
    pic = slide.shapes.add_picture(path, Inches(left), Inches(top), Inches(width), Inches(height))
    return pic


def add_table(slide, data, left, top, width, height, font_size=11, col_widths=None,
              header=True):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)
    for r in range(rows):
        table.rows[r].height = Inches(height / rows)
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (r == 0 or c > 0) else PP_ALIGN.LEFT
            run = p.add_run(); run.text = str(data[r][c])
            set_font(run, font_size, r == 0, CREAM if (header and r == 0) else DARK)
            cell.fill.solid()
            if header and r == 0:
                cell.fill.fore_color.rgb = DARK
            else:
                cell.fill.fore_color.rgb = CREAM if r % 2 else LIGHT
    return table


def main():
    prs = Presentation(TEMPLATE)
    remove_all_slides(prs)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 title: full-bleed project frame + Coffee overlay
    s = prs.slides.add_slide(prs.slide_layouts[6])
    clear_placeholders(s)
    s.shapes.add_picture(os.path.join(ASSETS, 'cover_dark.jpg'), 0, 0,
                         width=prs.slide_width, height=prs.slide_height)
    add_text(s, 0.85, 1.05, 7.2, 0.4, '机器学习课程考核 · 任务四', 16, False, CREAM)
    add_text(s, 0.85, 1.55, 7.6, 1.5, '螺母对角拧紧\n顺序检测', 44, True, CREAM)
    add_text(s, 0.85, 3.15, 7.0, 0.9, 'YOLO11n + OBB 关键点 + 时序状态机', 20, False, CREAM)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.87), Inches(4.18),
                              Inches(1.4), Inches(0.06))
    line.fill.solid(); line.fill.fore_color.rgb = ORANGE; line.line.fill.background()
    add_text(s, 0.87, 4.48, 6.8, 1.5,
             '姓名：____________    学号：____________\n指导教师：____________\n2026 年 12 月',
             15, False, CREAM)
    add_notes(s, '各位老师好，我的考核任务是任务四：螺母对角拧紧顺序检测。'
                 '方案输入装配视频，逐帧检测扳手、螺母和法兰四点，输出每个螺母的操作顺序，'
                 '并按对角规则判断顺序是否正确，最后生成带检测框和判定的视频。')
    # 2 task & challenges
    s = base_slide(prs, '任务目标与主要难点', '视频输入 → 螺母编号 → 顺序判定', 2)
    add_text(s, 0.6, 1.25, 5.6, 0.4, '任务目标', 18, True, BLUE)
    add_bullets(s, 0.6, 1.7, 5.9, 4.6, [
        '识别扳手、螺母与法兰四角点',
        '判断当前正在操作哪个螺母（固定编号 1–4）',
        '将连续操作转成序列，如 [4, 2, 3, 1]',
        '按对角规则输出“顺序正确 / 顺序错误”',
        '在独立测试视频上评估顺序判断正确率',
        '保存带检测框、序列和判定的演示视频',
    ], 16)
    add_text(s, 7.0, 1.25, 5.6, 0.4, '主要难点', 18, True, ORANGE)
    add_bullets(s, 7.0, 1.7, 5.9, 4.6, [
        'valve_dot 只有约 17 px，属小目标',
        '手部频繁遮挡扳手头与法兰点',
        '阀体被拿起、旋转，相机也在动',
        '扳手悬空 vs 真正咬合难以区分',
        '跨相机/光照时检测性能下降',
        '数据来自稀疏抽帧，时序信息有限',
    ], 16)
    add_text(s, 0.6, 6.45, 12.2, 0.35, '评价：检测 mAP、关键点 PCK、序列一致率、逐帧一致率、顺序判定正确率', 13, True, BLUE)
    add_notes(s, '任务不仅是检测，还要把连续帧变成操作序列。难点主要在阀体运动、手部遮挡、小目标，'
                 '以及“扳手靠近螺母”和“真正咬合”在二维图像上很相似。')

    # 3 pipeline
    s = base_slide(prs, '总体方案：三层结构', '感知 → 时序 → 决策', 3)
    add_picture(s, 'flow.png', 0.55, 1.35, width=12.2, border=False)
    add_text(s, 0.55, 5.85, 12.2, 0.8,
             '输出：每个螺母的操作时间、方向、累计角度、最终序列与“顺序正确/错误”判定；同时保存带框视频、CSV 与 JSON。',
             13, False, GRAY)
    add_notes(s, '整体分三层：感知层用检测、旋转框和关键点拿到目标；时序层用法兰四点编号、卡尔曼滤波和'
                 '观测帧门控把逐帧结果平滑成操作段；决策层按对角规则判断顺序并输出视频。')

    # 4 data split
    s = base_slide(prs, '数据与防泄漏划分', 'Roboflow MechAssist，881 张图，3 个视频家族', 4)
    data = [
        ['视频家族', '文件命名', '图片数', '主用途'],
        ['1080p 无时间戳', 'frame_N', '487', 'train'],
        ['1080p 有时间戳', 'frame_N_M', '210', 'val'],
        ['720p 有时间戳', 'frame_N_M', '184', 'test'],
    ]
    add_table(s, data, 0.6, 1.35, 6.2, 2.5, 13, col_widths=[1.7, 1.4, 1.0, 1.1])
    add_text(s, 0.6, 4.05, 6.2, 0.35, '按整段视频家族划分，避免同段帧跨 split 泄漏', 12, True, ORANGE)
    add_text(s, 7.2, 1.3, 5.5, 0.4, '类别与标注', 18, True, BLUE)
    add_bullets(s, 7.2, 1.75, 5.5, 4.8, [
        '检测：hand / nut / wrench（原 11 类重映射）',
        '旋转框：wrench_head / valve_dot',
        '关键点：每个扳手头 3 点（tip1 / tip2 / center）',
        '检测集：487 / 210 / 184',
        'OBB 集：380 / 167 / 156（28 帧无 OBB 标注）',
        '关键点：1222 个完整头部实例',
    ], 15)
    add_notes(s, 'Roboflow 原始 split 是随机切帧，会泄漏。我们按三个视频家族重新划分：'
                 '1080p 无时间戳做 train，1080p 有时间戳做 val，720p 做独立 test。')

    # 5 annotation examples
    s = base_slide(prs, '标注与数据集', '检测框、旋转框、钳口关键点', 5)
    add_picture(s, 'data_example.jpg', 0.55, 1.25, width=4.6)
    add_text(s, 0.55, 3.95, 4.6, 0.3, '检测 / OBB / 法兰四点', 11, True, GRAY, PP_ALIGN.CENTER)
    add_picture(s, 'keypoints.jpg', 5.35, 1.25, width=3.7)
    add_text(s, 5.35, 3.95, 3.7, 0.3, '钳口三点：tip1 / tip2 / center', 11, True, GRAY, PP_ALIGN.CENTER)
    add_picture(s, 'diagonal.png', 9.35, 1.15, width=3.4, border=False)
    add_text(s, 9.35, 4.25, 3.4, 0.3, '四孔编号与对角关系', 11, True, GRAY, PP_ALIGN.CENTER)
    add_bullets(s, 0.55, 4.55, 12.2, 2.0, [
        'OBB：1276 个 wrench_head、2326 个 valve_dot；valve_dot 用于建立法兰坐标系与螺母编号',
        '关键点：711 个 JSON、1222 个完整头部；转换时按“钳口内侧方向”统一 tip1/tip2 顺序',
        '所有图片使用硬链接与纯英文路径，避免中文路径与重复占空间',
    ], 13)
    add_notes(s, '这张图展示三类标注。旋转框用于阀体坐标系和头部方向；三点标注用于接触判断；'
                 '四孔编号用于对角规则。标注全部由本人完成。')

    # 6 detection model
    s = base_slide(prs, '检测模型：YOLO11n', '3 类：hand / nut / wrench', 6)
    add_picture(s, 'metrics.png', 7.0, 1.25, width=5.8)
    add_text(s, 0.6, 1.25, 6.0, 0.4, '训练配置', 18, True, BLUE)
    add_bullets(s, 0.6, 1.7, 6.0, 3.0, [
        '预训练 YOLO11n，输入 1280，batch 4',
        '100 epoch 上限，patience=30，seed=0',
        '59 epoch 早停，best epoch 29',
        '默认增强：mosaic、HSV、尺度、水平翻转',
    ], 15)
    add_text(s, 0.6, 3.55, 6.0, 0.6, '环境：RTX 4060 8GB · ultralytics 8.4.191 · torch 2.14 cu126', 11, False, GRAY)
    add_text(s, 0.6, 4.35, 6.0, 0.4, '测试族分类别 mAP@0.5', 15, True, BLUE)
    data = [['类别', 'mAP@0.5', 'mAP@0.5:0.95'],
            ['nut', '0.937', '0.433'],
            ['hand', '0.907', '0.603'],
            ['wrench', '0.592', '0.306']]
    add_table(s, data, 0.6, 4.8, 5.7, 1.6, 11, col_widths=[1.6, 1.5, 1.7])
    add_notes(s, '检测模型用 YOLO11n，nut 的 mAP50 达到 0.937，足以支撑螺母定位。'
                 'wrench 整框受手臂影响较大，但下游主要使用 OBB 头部，不依赖整框。')

    # 7 training curves
    s = base_slide(prs, '训练过程与早停', '检测 / OBB / pose 的训练曲线', 7)
    add_picture(s, 'curves.png', 1.1, 1.25, width=11.1, border=False)
    add_bullets(s, 0.6, 5.72, 12.2, 1.0, [
        '检测 59 epoch（best 29）；OBB 57 epoch（best 27）；pose 51 epoch（best 23）',
        '验证集来自不同视频家族，早停以验证集 fitness 为准；同域适配固定 30 epoch 取 last',
    ], 13)
    add_notes(s, '训练曲线显示模型在验证集上能稳定收敛，检测和 OBB 的 mAP50 在 0.8 以上，'
                 'pose 的 mAP50 约 0.81。早停用于避免过拟合。')

    # 8 keypoint optimization
    s = base_slide(prs, '关键点优化：全图 pose → 头部裁剪回归', '同相机 25 帧微调后 PCK@0.1 达 0.957', 8)
    add_picture(s, 'pck.png', 0.55, 1.3, width=6.6)
    add_text(s, 7.45, 1.25, 5.3, 0.4, '为什么换裁剪回归？', 18, True, BLUE)
    add_bullets(s, 7.45, 1.7, 5.3, 3.2, [
        '全图 pose 在 720p 下钳口尖误差约 4% 框对角线',
        '头部裁剪 192×192，ResNet18 只回归 3 点',
        '旋转/缩放/翻转增强，尖权重 2×',
        '跨相机 PCK@0.1：0.735 → 0.911',
        '同相机 PCK@0.1：0.905 → 0.957',
    ], 14)
    add_text(s, 7.45, 5.25, 5.3, 1.0,
             '中心 PCK@0.1 0.983，两尖 0.944 / 0.944', 14, True, GREEN)
    add_notes(s, '全图关键点模型在 720p 下两个尖的精度不够，导致接触判断不稳定。'
                 '我们改为在头部框内裁剪 192×192 再回归，尖的 PCK@0.1 提升到 0.94 以上。')

    # 9 temporal logic
    s = base_slide(prs, '时序判定：法兰编号与对角规则', '四点编号 → 跟踪 → 操作段 → 判定', 9)
    add_picture(s, 'diagonal.png', 0.55, 1.1, width=3.6, border=False)
    add_bullets(s, 4.45, 1.3, 8.3, 5.2, [
        '四个 valve_dot 按顺时针编号，KF + 相似变换在遮挡时重构缺失点',
        '扳手头中心映射到法兰 canonical 坐标，离哪个孔最近即为当前螺母',
        'observed-frame gate：每段操作至少 2 帧真实头部检测、观测占比 ≥25%',
        '平滑窗口 + 填短空档 + run 合并，每个螺母只记录首次有效操作',
        '对角对 (1,3)、(2,4)；合法序列如 [4,2,3,1]',
        '接触门控：钳口两尖、中心与孔位的几何关系，严格模式可选',
    ], 15)
    add_notes(s, '时序层的核心是四点编号：法兰怎么转，编号都不变。'
                 '之后按最近孔位判断在操作哪个螺母，再用观测帧门控和去抖把悬空/预测帧过滤掉。')

    # 10 adaptation
    s = base_slide(prs, '同域少样本适配：clipA → clipB', '目标相机 25–32 帧，收益最大', 10)
    add_picture(s, 'adapt.png', 0.55, 1.3, width=6.4)
    data = [['模型', '基线', '微调 last', '提升'],
            ['OBB mAP50', '0.867', '0.948', '+0.081'],
            ['OBB mAP50-95', '0.656', '0.757', '+0.101'],
            ['检测 mAP50', '0.829', '0.886', '+0.057'],
            ['检测 mAP50-95', '0.471', '0.580', '+0.109']]
    add_table(s, data, 7.2, 1.45, 5.5, 2.6, 12, col_widths=[1.7, 1.1, 1.3, 1.1])
    add_bullets(s, 7.2, 4.35, 5.5, 2.0, [
        'clipB 完全未参与训练/选模',
        'part1 帧一致率 0.936 → 0.981',
        '无头部帧 11 → 0',
        '结论：跨相机域差异是主瓶颈',
    ], 13)
    add_notes(s, '盲测时用零样本模型；如果目标相机能提供 20–50 帧标定数据，同域微调收益非常明显，'
                 'OBB mAP50 从 0.867 提到 0.948。')

    # 11 end-to-end results
    s = base_slide(prs, '端到端结果', '独立测试片段与演示视频', 11)
    data = [['视频', '配置', '序列', '判定', '帧一致率', '无头部帧'],
            ['part1', '零样本', '[4,2,3,1]', 'OK', '0.936', '11'],
            ['part1', '同域微调', '[4,2,3,1]', 'OK', '0.981', '0'],
            ['clipB', '零样本', '[4,2,3,1]', 'OK', '0.953', '33'],
            ['clipB', '同域微调', '[4,2,3,1]', 'OK', '0.986', '10'],
            ['partB', '同域+接触门控', '[4,2,3,1]', 'OK', '—', '—'],
            ['partA', '同域+接触门控', '[3]', '不完整', '—', '—']]
    add_table(s, data, 0.55, 1.3, 7.8, 4.4, 11, col_widths=[1.1, 1.8, 1.4, 0.9, 1.3, 1.2])
    add_text(s, 8.7, 1.3, 4.0, 0.4, '说明', 17, True, BLUE)
    add_bullets(s, 8.7, 1.75, 4.0, 4.8, [
        '序列完全一致，判定一致',
        'part1 帧一致率提升到 0.981',
        '无头部帧明显减少',
        'partA 仅 1 次短操作，接触门控未额外增加假操作',
        '错误顺序视频稳定判 WRONG',
    ], 13)
    add_notes(s, '在独立片段上，正确顺序都输出 [4,2,3,1]；同域微调后逐帧一致率提升到 0.98，'
                 '无头部帧大幅减少。错误顺序视频判 WRONG。')

    # 12 wrong order demo
    s = base_slide(prs, '错误顺序验证', '同一批真实操作片段，仅改变操作顺序', 12)
    add_picture(s, 'frame_correct.jpg', 0.55, 1.3, width=6.0)
    add_text(s, 0.55, 4.7, 6.0, 0.4, '正确顺序 [4,2,3,1] → OK', 15, True, GREEN, PP_ALIGN.CENTER)
    add_picture(s, 'frame_wrong.jpg', 6.8, 1.3, width=6.0)
    add_text(s, 6.8, 4.7, 6.0, 0.4, '错误顺序 [4,3,2,1] → WRONG', 15, True, ORANGE, PP_ALIGN.CENTER)
    add_bullets(s, 0.6, 5.35, 12.2, 1.4, [
        '构造方法：取 part1 的四段操作 N4/N2/N3/N1，交换 N2 与 N3，再拼接；两视频使用同一批源帧',
        '判定理由：错误视频首对 4–3 是相邻螺母，不满足“第二颗在对角”',
    ], 12)
    add_notes(s, '真实错误视频很难找，所以用真实操作片段重新排序构造负样本。'
                 '同一批源帧，只改变顺序：正确顺序通过，错误顺序被判 WRONG。')

    # 13 demo / outputs
    s = base_slide(prs, '演示与输出', '带检测框、螺母编号、序列和判定的视频', 13)
    add_picture(s, 'frame_detect.jpg', 0.55, 1.25, width=7.2)
    add_text(s, 8.2, 1.25, 4.5, 0.4, '输出文件', 18, True, BLUE)
    add_bullets(s, 8.2, 1.7, 4.6, 4.5, [
        'model_*.mp4：带框与判定视频',
        'model_*.json：序列 / verdict / 接触统计',
        'model_*.csv：逐帧标签、角度、接触特征',
        'results/*.md：实验对比报告',
        'run_in_pycharm.py：一键运行',
    ], 14)
    add_text(s, 8.2, 6.1, 4.6, 0.5, '现场可打开 mp4 演示', 13, True, ORANGE)
    add_notes(s, '演示时直接播放带框视频：可以看到螺母编号、当前操作、累计角度、序列和最终判定。'
                 '同时保留 JSON/CSV 供分析。')

    # 14 comparison experiments
    s = base_slide(prs, '对比实验', '模型规模、分辨率、TTA、训练数据量、时序参数', 14)
    data = [['实验', '结果', '结论'],
            ['1280 vs 1536/1920 推理', 'mAP50 0.812 → 0.588 / 0.170', '1280 最佳'],
            ['detect + TTA', 'mAP50 0.812 → 0.869', '有效，可选'],
            ['YOLO11s vs n', '0.758 vs 0.812', '小数据下 s 更差'],
            ['OBB train+val', '0.814 / 0.654', '无收益'],
            ['置信度 0.02–0.70', '序列均正确', '鲁棒'],
            ['平滑 1–11 / 停留 1–5', '序列均正确', '去抖稳定']]
    add_table(s, data, 0.55, 1.3, 12.2, 4.4, 12, col_widths=[3.2, 4.8, 3.8])
    add_text(s, 0.6, 6.0, 12.2, 0.6,
             '结论：数据/相机域差异是主瓶颈；扩大模型或盲目加广角数据无效，少量目标域数据最有效。',
             13, True, ORANGE)
    add_notes(s, '对比实验说明两件事：输入分辨率要匹配训练；盲目加大模型或加数据没有收益，'
                 '目标相机少量标注数据收益最大。')

    # 15 limitations
    s = base_slide(prs, '局限与改进方向', '已完成可用闭环，仍有提升空间', 15)
    add_text(s, 0.6, 1.25, 5.8, 0.4, '当前局限', 18, True, ORANGE)
    add_bullets(s, 0.6, 1.7, 5.9, 4.8, [
        '原始视频未提供，测试视频由稀疏抽帧重建',
        '方向角在稀疏帧上置信度有限',
        '悬空/咬合困难样本仍不足',
        '错误顺序视频为人工构造，不是真实拍摄',
        '顺序正确率目前只有少量独立片段',
        '裁剪关键点依赖头部 OBB 框',
    ], 14)
    add_text(s, 7.0, 1.25, 5.7, 0.4, '改进方向', 18, True, GREEN)
    add_bullets(s, 7.0, 1.7, 5.7, 4.8, [
        '补充更困难的悬空/遮挡视频，完善几何阈值',
        '连续 30fps 视频上用光流/特征跟踪估计方向',
        '关键点热力图回归 / 钳口分割',
        '用教师独立测试视频做最终评估',
        'TensorRT/ONNX 部署加速',
    ], 14)
    add_notes(s, '当前系统已经能完成检测、编号、序列和判定闭环，但稀疏视频和悬空样本限制了进一步验证。'
                 '下一步重点是更困难的悬空视频和真实连续视频。')

    # 16 summary
    s = base_slide(prs, '总结', '检测 + 时序 + 判定 + 可视化', 16)
    add_bullets(s, 0.6, 1.35, 12.2, 3.2, [
        '完成 YOLO11n 检测、YOLO11n-OBB、关键点与接触门控的完整视频流水线',
        '独立测试族：检测 mAP50 0.812，OBB mAP50 0.856',
        '同域适配：OBB mAP50 0.948，检测 mAP50 0.886，part1 帧一致率 0.981',
        '正确顺序 [4,2,3,1] OK；构造错误顺序 [4,3,2,1] WRONG',
        '裁剪关键点 PCK@0.1 0.957，使严格接触门控可用',
    ], 17)
    add_text(s, 0.6, 5.0, 12.2, 0.6, '谢谢各位老师，请批评指正！', 26, True, DARK, PP_ALIGN.CENTER)
    add_notes(s, '最后总结：方案完成了从视频到顺序判定的完整闭环，检测、适配、关键点和错误顺序验证都有量化结果。'
                 '谢谢各位老师，欢迎提问。')

    prs.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()
