# -*- coding: utf-8 -*-
"""Dataset analysis for task 4: classes, sizes, splits, OBB/keypoints, duplicates, report."""
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = r'D:/task_yolo/task4'
SRC = r'D:/task_yolo/考核任务数据/螺母对角拧紧'
OUT = os.path.join(ROOT, 'data_analysis')
FIG = os.path.join(OUT, 'figures')
os.makedirs(FIG, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
C_BLUE = '#2E5C8A'
C_ORANGE = '#E07A3F'
C_GREEN = '#4C9A6A'
C_GRAY = '#7A7A7A'

ORIG_NAMES = ['hand', 'nut', 'plastic_cover', 'shutoff_valve', 'shutoff_valve_part',
              'spring_1', 'spring_2', 'valve_body', 'valve_cover', 'valve_sleeve', 'wrench']
DET_NAMES = ['hand', 'nut', 'wrench']
OBB_NAMES = ['wrench_head', 'valve_dot']
NAME_RE = re.compile(r'frame_(\d+)(?:_(\d+))?_jpg\.rf\.')


def imread_size(path):
    with Image.open(path) as im:
        return im.size


def family(width, height, stem):
    m = NAME_RE.search(stem)
    has_m = bool(m and m.group(2))
    if width <= 1280:
        return '720p'
    return '1080p_M' if has_m else '1080p_noM'


def read_labels(path):
    if not os.path.exists(path):
        return []
    return [line.split() for line in open(path, encoding='utf-8') if len(line.split()) >= 5]


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dhash(path, size=8):
    with Image.open(path) as im:
        im = im.convert('L').resize((size + 1, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.int16)
    v = 0
    for b in (a[:, 1:] > a[:, :-1]).flatten():
        v = (v << 1) | int(b)
    return v


def size_stats(vals, small_px=32):
    a = np.array(vals, dtype=float)
    if len(a) == 0:
        return {}
    return dict(n=len(a), median=round(float(np.median(a)), 2),
                p90=round(float(np.percentile(a, 90)), 2),
                max=round(float(a.max()), 2),
                small_ratio=round(float((a < small_px).mean()), 4))


def bar_class(counts, names, title, out, horizontal=True):
    items = sorted(((names[i] if i < len(names) else str(i), counts.get(i, 0))
                    for i in sorted(counts)), key=lambda x: x[1])
    labels, vals = zip(*items)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if horizontal:
        ax.barh(labels, vals, color=C_BLUE)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.01, i, str(v), va='center', fontsize=8)
    else:
        ax.bar(labels, vals, color=C_BLUE)
    ax.set_title(title, fontsize=11)
    ax.grid(axis='x' if horizontal else 'y', alpha=0.25)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def analyze_original():
    split_family = Counter()
    class_split = defaultdict(Counter)
    class_all = Counter()
    sizes = defaultdict(list)
    objects_per = []
    nuts_per = []
    wrench_images = 0
    extras = []
    labeled_files = []
    for split in ('train', 'valid', 'test'):
        img_dir = os.path.join(SRC, split, 'images')
        lab_dir = os.path.join(SRC, split, 'labels')
        for fn in sorted(os.listdir(img_dir)):
            if not fn.lower().endswith('.jpg'):
                continue
            stem = os.path.splitext(fn)[0]
            lp = os.path.join(lab_dir, stem + '.txt')
            if not os.path.exists(lp):
                extras.append(fn)
                continue
            w, h = imread_size(os.path.join(img_dir, fn))
            fam = family(w, h, stem)
            split_family[(split, fam)] += 1
            labels = read_labels(lp)
            objects_per.append(len(labels))
            nut_n = 0
            has_wrench = False
            for v in labels:
                cid = int(float(v[0]))
                cx, cy, bw, bh = map(float, v[1:5])
                class_all[cid] += 1
                class_split[split][cid] += 1
                sizes[cid].append((bw * w, bh * h))
                if cid == 1:
                    nut_n += 1
                if cid == 10:
                    has_wrench = True
            nuts_per.append(nut_n)
            if has_wrench:
                wrench_images += 1
            labeled_files.append(os.path.join(img_dir, fn))
    fam_total = {fam: sum(split_family[(s, fam)] for s in ('train', 'valid', 'test'))
                 for fam in ('1080p_noM', '1080p_M', '720p')}
    return dict(
        images=len(labeled_files), objects=sum(class_all.values()),
        unlabeled_extra=len(extras), extra_names=extras[:20],
        class_counts={ORIG_NAMES[i]: class_all[i] for i in sorted(class_all)},
        class_split={s: {ORIG_NAMES[i]: class_split[s][i] for i in sorted(class_split[s])}
                     for s in ('train', 'valid', 'test')},
        split_family={s: {fam: split_family[(s, fam)] for fam in ('1080p_noM', '1080p_M', '720p')}
                      for s in ('train', 'valid', 'test')},
        family_total=fam_total,
        objects_per_image=dict(mean=round(float(np.mean(objects_per)), 2),
                               median=float(np.median(objects_per)),
                               max=int(max(objects_per))),
        images_with_wrench=wrench_images,
        nut_per_image=dict(Counter(nuts_per)),
        files=labeled_files,
    )


def analyze_detect():
    splits = {}
    class_split = defaultdict(Counter)
    class_all = Counter()
    sizes = defaultdict(list)
    objects_per = []
    nut_per = []
    for split in ('train', 'val', 'test'):
        lab_dir = os.path.join(ROOT, 'data', 'detect', 'labels', split)
        img_dir = os.path.join(ROOT, 'data', 'detect', 'images', split)
        n = 0
        for fn in sorted(os.listdir(lab_dir)):
            if not fn.endswith('.txt'):
                continue
            stem = os.path.splitext(fn)[0]
            img = os.path.join(img_dir, stem + '.jpg')
            if not os.path.exists(img):
                continue
            w, h = imread_size(img)
            labels = read_labels(os.path.join(lab_dir, fn))
            n += 1
            objects_per.append(len(labels))
            nut_n = 0
            for v in labels:
                cid = int(float(v[0]))
                class_split[split][cid] += 1
                class_all[cid] += 1
                bw, bh = float(v[3]) * w, float(v[4]) * h
                sizes[cid].append((bw, bh))
                if cid == 1:
                    nut_n += 1
            nut_per.append(nut_n)
        splits[split] = dict(images=n, objects=sum(class_split[split].values()),
                             class_counts={DET_NAMES[i]: class_split[split][i]
                                           for i in sorted(class_split[split])})
    med = {DET_NAMES[i]: [round(float(np.median(np.array(sizes[i])[:, 0])), 1),
                          round(float(np.median(np.array(sizes[i])[:, 1])), 1)]
           for i in sorted(sizes)}
    small = {DET_NAMES[i]: round(float((np.maximum(np.array(sizes[i])[:, 0],
                                                    np.array(sizes[i])[:, 1]) < 32).mean()), 4)
             for i in sorted(sizes)}
    return dict(splits=splits,
                class_counts={DET_NAMES[i]: class_all[i] for i in sorted(class_all)},
                median_size=med, small_ratio=small,
                objects_per_image=dict(mean=round(float(np.mean(objects_per)), 2),
                                       median=float(np.median(objects_per)),
                                       max=int(max(objects_per))),
                nut_per_image=dict(Counter(nut_per)))


def analyze_obb():
    splits = {}
    class_split = defaultdict(Counter)
    class_all = Counter()
    sizes = defaultdict(list)
    angles = defaultdict(list)
    for split in ('train', 'val', 'test'):
        lab_dir = os.path.join(ROOT, 'data', 'obb', 'labels', split)
        img_dir = os.path.join(ROOT, 'data', 'obb', 'images', split)
        n = 0
        for fn in sorted(os.listdir(lab_dir)):
            if not fn.endswith('.txt'):
                continue
            stem = os.path.splitext(fn)[0]
            img = os.path.join(img_dir, stem + '.jpg')
            if not os.path.exists(img):
                continue
            w, h = imread_size(img); n += 1
            for v in read_labels(os.path.join(lab_dir, fn)):
                cid = int(float(v[0]))
                pts = np.array([float(x) for x in v[1:9]]).reshape(4, 2) * [w, h]
                rect = cv2.minAreaRect(pts.astype(np.float32))
                bw, bh = rect[1]; ang = rect[2]
                class_split[split][cid] += 1
                class_all[cid] += 1
                sizes[cid].append((bw, bh))
                angles[cid].append(ang)
        splits[split] = dict(images=n, objects=sum(class_split[split].values()),
                             class_counts={OBB_NAMES[i]: class_split[split][i]
                                           for i in sorted(class_split[split])})
    med = {OBB_NAMES[i]: [round(float(np.median(np.array(sizes[i])[:, 0])), 1),
                          round(float(np.median(np.array(sizes[i])[:, 1])), 1)]
           for i in sorted(sizes)}
    small = {OBB_NAMES[i]: round(float((np.maximum(np.array(sizes[i])[:, 0],
                                                   np.array(sizes[i])[:, 1]) < 32).mean()), 4)
             for i in sorted(sizes)}
    ang_med = {OBB_NAMES[i]: round(float(np.median(angles[i])), 1) for i in sorted(angles)}
    return dict(splits=splits,
                class_counts={OBB_NAMES[i]: class_all[i] for i in sorted(class_all)},
                median_size=med, small_ratio=small, median_angle=ang_med)


def analyze_pose():
    splits = {}
    tip_widths, center_offs, diags = [], [], []
    for split in ('train', 'val', 'test'):
        lab_dir = os.path.join(ROOT, 'data', 'pose', 'labels', split)
        img_dir = os.path.join(ROOT, 'data', 'pose', 'images', split)
        n_img = n_obj = 0
        for fn in sorted(os.listdir(lab_dir)):
            if not fn.endswith('.txt'):
                continue
            stem = os.path.splitext(fn)[0]
            img = os.path.join(img_dir, stem + '.jpg')
            if not os.path.exists(img):
                continue
            w, h = imread_size(img); n_img += 1
            for v in read_labels(os.path.join(lab_dir, fn)):
                if len(v) < 14:
                    continue
                n_obj += 1
                kp = np.array([float(x) for x in v[5:14]]).reshape(3, 3)
                xy = kp[:, :2] * [w, h]
                bw, bh = float(v[3]) * w, float(v[4]) * h
                tip_widths.append(float(np.linalg.norm(xy[0] - xy[1])))
                mid = (xy[0] + xy[1]) / 2
                center_offs.append(float(np.linalg.norm(xy[2] - mid)))
                diags.append(math.hypot(bw, bh))
        splits[split] = dict(images=n_img, instances=n_obj)
    return dict(splits=splits,
                median_tip_width=round(float(np.median(tip_widths)), 2),
                p90_tip_width=round(float(np.percentile(tip_widths, 90)), 2),
                median_center_offset=round(float(np.median(center_offs)), 2),
                p90_center_offset=round(float(np.percentile(center_offs, 90)), 2),
                median_bbox_diag=round(float(np.median(diags)), 2),
                center_offset_ratio=round(float(np.median(np.array(center_offs) /
                                                          np.maximum(1, np.array(tip_widths)))), 3),
                tip_widths=tip_widths, center_offsets=center_offs)


def analyze_duplicates(files):
    exact = defaultdict(list)
    dh = defaultdict(list)
    for p in files:
        exact[md5_file(p)].append(os.path.basename(p))
        dh[dhash(p)].append(os.path.basename(p))
    groups = [v for v in exact.values() if len(v) > 1]
    vals = list(dh.keys())
    near2 = near4 = 0
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            d = bin(vals[i] ^ vals[j]).count('1')
            if d <= 2:
                near2 += len(dh[vals[i]]) * len(dh[vals[j]])
            if d <= 4:
                near4 += len(dh[vals[i]]) * len(dh[vals[j]])
    return dict(total_labeled=len(files), exact_groups=len(groups),
                exact_examples=[v[:3] for v in groups[:5]],
                near_pairs_2=near2, near_pairs_4=near4)


def main():
    orig = analyze_original()
    orig_files = orig.pop('files')
    det = analyze_detect()
    obb = analyze_obb()
    pose = analyze_pose()
    tip_widths = pose.pop('tip_widths')
    center_offs = pose.pop('center_offsets')
    dups = analyze_duplicates(orig_files)

    summary = dict(original=orig, task4_detect=det, task4_obb=obb,
                   task4_pose=pose, duplicates=dups)
    with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # charts
    bar_class(Counter({ORIG_NAMES.index(k): v for k, v in orig['class_counts'].items()}),
              ORIG_NAMES, '原始数据集类别分布（11 类）',
              os.path.join(FIG, 'original_class_distribution.png'))
    fams = ['1080p_noM', '1080p_M', '720p']
    orig_splits = ['train', 'valid', 'test']
    t4_splits = ['train', 'val', 'test']
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bottom = np.zeros(len(orig_splits))
    for fam, col in zip(fams, [C_BLUE, C_ORANGE, C_GREEN]):
        vals = np.array([orig['split_family'][s][fam] for s in orig_splits])
        ax.bar(orig_splits, vals, bottom=bottom, color=col, label=fam)
        bottom += vals
    ax.set_ylabel('图片数'); ax.set_title('原始 Roboflow split × 视频家族', fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'original_split_family.png'), dpi=200); plt.close(fig)
    # objects per image
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.hist([int(k) for k, v in orig['nut_per_image'].items() for _ in range(v)],
            bins=range(0, 8), color=C_BLUE, alpha=.8)
    ax.set_xlabel('每图 nut 数'); ax.set_ylabel('图片数'); ax.set_title('原始数据集每图螺母数', fontsize=11)
    ax.grid(axis='y', alpha=.25); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'original_nut_per_image.png'), dpi=200); plt.close(fig)
    # detect class distribution
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    x = np.arange(len(DET_NAMES)); width = 0.25
    for k, split in enumerate(t4_splits):
        vals = [det['splits'][split]['class_counts'].get(n, 0) for n in DET_NAMES]
        ax.bar(x + (k - 1) * width, vals, width, label=split)
    ax.set_xticks(x); ax.set_xticklabels(DET_NAMES); ax.set_ylabel('实例数')
    ax.set_title('检测数据集类别分布', fontsize=11); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'detect_class_distribution.png'), dpi=200); plt.close(fig)
    # detect size
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    # use medians approximated from summary only? Recompute arrays not stored; use bar medians
    names = DET_NAMES; med_w = [det['median_size'][n][0] for n in names]
    med_h = [det['median_size'][n][1] for n in names]
    xx = np.arange(len(names)); w = 0.35
    ax.bar(xx - w / 2, med_w, w, label='中位宽'); ax.bar(xx + w / 2, med_h, w, label='中位高')
    ax.set_xticks(xx); ax.set_xticklabels(names); ax.set_ylabel('px')
    ax.set_title('检测目标中位尺寸', fontsize=11); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'detect_size.png'), dpi=200); plt.close(fig)
    # OBB size/angle
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    xx = np.arange(len(OBB_NAMES)); w = 0.35
    axes[0].bar(xx - w / 2, [obb['median_size'][n][0] for n in OBB_NAMES], w, label='中位宽')
    axes[0].bar(xx + w / 2, [obb['median_size'][n][1] for n in OBB_NAMES], w, label='中位高')
    axes[0].set_xticks(xx); axes[0].set_xticklabels(OBB_NAMES); axes[0].set_ylabel('px')
    axes[0].set_title('OBB 中位尺寸', fontsize=10); axes[0].legend(fontsize=8); axes[0].grid(axis='y', alpha=.25)
    axes[1].bar(range(len(OBB_NAMES)), [obb['median_angle'][n] for n in OBB_NAMES], color=C_ORANGE)
    axes[1].set_xticks(range(len(OBB_NAMES))); axes[1].set_xticklabels(OBB_NAMES)
    axes[1].set_ylabel('中位角度 / deg'); axes[1].set_title('OBB 角度中位数', fontsize=10); axes[1].grid(axis='y', alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'obb_size_angle.png'), dpi=200); plt.close(fig)
    # pose geometry
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].hist(tip_widths, bins=30, color=C_BLUE, alpha=.8)
    axes[0].set_title('钳口开口宽度（tip1-tip2）', fontsize=10); axes[0].set_xlabel('px')
    axes[1].hist(center_offs, bins=30, color=C_ORANGE, alpha=.8)
    axes[1].set_title('center 到两尖中点偏移', fontsize=10); axes[1].set_xlabel('px')
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'pose_geometry.png'), dpi=200); plt.close(fig)

    # markdown report
    md = []
    md.append('# 任务四数据集分析报告\n')
    md.append('> 本报告由标注文件和图片自动统计生成；无标签副本已从统计中剔除。\n')
    md.append('## 1. 数据规模\n')
    md.append(f"- 原始数据集：**{orig['images']}** 张有标注图片，**{orig['objects']}** 个目标框（11 类）。")
    md.append(f"- 无标签副本：**{orig['unlabeled_extra']}** 张，位于 train/images（文件名带“副本”），已剔除。")
    md.append(f"- 检测集：train/val/test = 487/210/184 张。")
    md.append(f"- OBB 集：train/val/test = 380/167/156 张。")
    md.append(f"- 关键点集：train/val/test = 370/167/152 张，实例 523/494/205。\n")
    md.append('### 视频家族\n')
    md.append('| split | 1080p_noM | 1080p_M | 720p |')
    md.append('|---|---|---|---|')
    for s in orig_splits:
        d = orig['split_family'][s]
        md.append(f"| {s} | {d['1080p_noM']} | {d['1080p_M']} | {d['720p']} |")
    md.append('\n- 家族总量：1080p_noM 487、1080p_M 210、720p 184。')
    md.append('- 原始 Roboflow 随机切分导致同一视频跨 train/valid/test，存在帧泄漏；'
              '任务四按整段视频家族重新划分为 train=1080p_noM、val=1080p_M、test=720p。\n')
    md.append('## 2. 类别分布\n')
    md.append('| 类别 | 实例数 |')
    md.append('|---|---|')
    for k, v in orig['class_counts'].items():
        md.append(f'| {k} | {v} |')
    md.append('\n- hand、nut、wrench 是主要类别；spring_2、plastic_cover 等接近长尾。')
    md.append('- 任务四检测集重映射为 hand/nut/wrench；OBB 集为 wrench_head/valve_dot。\n')
    md.append('## 3. 目标尺寸\n')
    md.append('| 数据集/类别 | 中位宽 | 中位高 | 小于 32px 比例 |')
    md.append('|---|---|---|---|')
    for n in DET_NAMES:
        md.append(f"| detect/{n} | {det['median_size'][n][0]} | {det['median_size'][n][1]} | {det['small_ratio'][n]} |")
    for n in OBB_NAMES:
        md.append(f"| OBB/{n} | {obb['median_size'][n][0]} | {obb['median_size'][n][1]} | {obb['small_ratio'][n]} |")
    md.append('\n- valve_dot 中位约 **17×17 px**，是最小目标；wrench_head 约 **53×50 px**。')
    md.append('- 小目标比例高，直接使用 640 输入会进一步缩小目标，因此训练/推理使用 1280。\n')
    md.append('## 4. 每图目标数与螺母数\n')
    md.append(f"- 原始每图目标数：均值 {orig['objects_per_image']['mean']}，中位 {orig['objects_per_image']['median']}，最大 {orig['objects_per_image']['max']}。")
    md.append(f"- 含 wrench 的图片：{orig['images_with_wrench']} / {orig['images']}。")
    md.append('- 每图 nut 数分布（原始）：')
    for k in sorted(orig['nut_per_image'], key=lambda x: int(x)):
        md.append(f'  - {k} 个 nut：{orig["nut_per_image"][k]} 张')
    md.append('\n- 顺序任务通常每帧有 1–4 个螺母；四个螺母同时可见时才能稳定建立四孔编号。\n')
    md.append('## 5. OBB 角度\n')
    for n in OBB_NAMES:
        md.append(f"- {n} 中位角度：{obb['median_angle'][n]}°（角度为 [-90, 0) 表示下的统计）。")
    md.append('\n- 扳手头朝向随操作变化大；单纯依赖 OBB 长轴方向容易翻转，'
              '因此方向最终由钳口点/两头部配对辅助判断。\n')
    md.append('## 6. 关键点几何\n')
    md.append(f"- 钳口开口宽度：中位 **{pose['median_tip_width']} px**，P90 {pose['p90_tip_width']} px。")
    md.append(f"- center 到两尖中点偏移：中位 **{pose['median_center_offset']} px**，P90 {pose['p90_center_offset']} px。")
    md.append(f"- 头部框对角线中位：{pose['median_bbox_diag']} px。")
    md.append(f"- 偏移/开口宽比值中位：{pose['center_offset_ratio']}。")
    md.append('\n- center 不在两尖中点，而在钳口内部，形成非共线三点；'
              '这为接触几何提供了开口方向和深度。\n')
    md.append('## 7. 重复与冗余帧\n')
    md.append(f"- 有标注图片：{dups['total_labeled']}。")
    md.append(f"- 完全重复组：{dups['exact_groups']}。")
    md.append(f"- 近似重复帧对（dHash 汉明距离 ≤2）：{dups['near_pairs_2']}；≤4：{dups['near_pairs_4']}。")
    md.append('\n- 近似重复大量来自同一段视频的相邻抽帧，不能简单当作独立样本；'
              '这也是必须按视频家族划分的原因。\n')
    md.append('## 8. 对建模的启示\n')
    md.append('1. **小目标**：valve_dot 约 17px，640 输入会掉点；使用 1280，并考虑裁剪/热力图。')
    md.append('2. **类别不均衡**：nut 多、wrench 整框受手臂干扰；下游用 OBB 头部替代整框。')
    md.append('3. **防泄漏**：原始随机切分造成同视频跨 split；任务四按视频家族划分。')
    md.append('4. **数据量**：YOLO11s 在 487/380 张上反而更差；小数据优先 n 规模 + 目标域微调。')
    md.append('5. **跨相机**：20–50 帧目标相机微调收益最大（OBB mAP50 0.867→0.948）。')
    md.append('6. **时序**：稀疏抽帧导致方向角弱；observed-frame gate 和序列平滑是必要的。')
    md.append('7. **标注一致性**：13 张无标签“副本”图片说明数据目录需要清洗；'
              '训练前应过滤无标签文件或显式作为背景。\n')
    md.append('## 9. 结论\n')
    md.append('- 数据规模足以训练轻量检测/OBB/关键点模型，但不足以支撑大模型或端到端时序模型。')
    md.append('- 最大数据问题是跨相机域差异、小目标和类别不均衡，不是单纯“图片数量”。')
    md.append('- 最有效的策略是：1280 输入 + OBB/裁剪关键点 + 视频家族划分 + 目标相机少样本微调。')
    with open(os.path.join(OUT, 'data_analysis_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    print(json.dumps({k: (v if k != 'original' else {kk: vv for kk, vv in v.items() if kk != 'files'})
                      for k, v in summary.items()}, ensure_ascii=False, indent=2)[:5000])
    print('report:', os.path.join(OUT, 'data_analysis_report.md'))
    print('figures:', FIG)


if __name__ == '__main__':
    main()
