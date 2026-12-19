# -*- coding: utf-8 -*-
"""Build ASCII-path YOLO datasets for task 4.

Source (Chinese path, read-only):
  D:/task_yolo/考核任务数据/螺母对角拧紧/{train,valid,test}/{images,labels}
  D:/task_yolo/考核任务数据/螺母对角拧紧/train/labels/label_wrench_dot/*.json

Output (ASCII path, hardlinks for images):
  task4/data/detect/{images,labels}/{train,val,test}
  task4/data/obb/{images,labels}/{train,val,test}
  task4/data/*/data.yaml
  task4/data/splits.csv

Split policy (whole-family, no frame leakage):
  - train: frame_N family (1920x1080, no M)        487 images
  - val  : frame_N_M family (1920x1080)           210 images
  - test : frame_N_M family (1280x720)            184 images
  The test camera/video is completely unseen during training and tuning.

Detect classes: 0 hand, 1 nut, 2 wrench (remapped from the 11-class source).
OBB classes:   0 wrench_head, 1 valve_dot (labelme oriented rectangles).
"""
import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter

import cv2
import numpy as np
from PIL import Image

SRC_CLASSES = ['hand', 'nut', 'plastic_cover', 'shutoff_valve', 'shutoff_valve_part',
               'spring_1', 'spring_2', 'valve_body', 'valve_cover', 'valve_sleeve', 'wrench']
DET_REMAP = {0: 0, 1: 1, 10: 2}  # hand, nut, wrench
DET_NAMES = ['hand', 'nut', 'wrench']
OBB_NAMES = ['wrench_head', 'valve_dot']

NAME_RE = re.compile(r'frame_(\d+)(?:_(\d+))?_jpg\.rf\.', re.IGNORECASE)
CLIP_A_MAX_M = 5204
CLIP_B_MIN_M = 24033


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def parse_meta(path):
    fn = os.path.basename(path)
    m = NAME_RE.search(fn)
    N = int(m.group(1))
    M = int(m.group(2)) if m.group(2) else None
    with Image.open(path) as im:
        w, h = im.size
    return dict(N=N, M=M, w=w, h=h)


def family(meta):
    if meta['w'] <= 1280:
        return 'video_720p'
    return 'video_1080p_M' if meta['M'] is not None else 'video_1080p_noM'


def clip_of(meta):
    if meta['w'] > 1280 or meta['M'] is None:
        return None
    if meta['M'] <= CLIP_A_MAX_M:
        return 'clipA'
    if meta['M'] >= CLIP_B_MIN_M:
        return 'clipB'
    return 'clip_mid'


def shape_to_poly(shape):
    st = shape.get('shape_type')
    pts = shape.get('points') or []
    if st == 'rectangle' and len(pts) >= 2:
        (x1, y1), (x2, y2) = pts[0], pts[1]
        poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    elif st in ('oriented_rectangle', 'polygon') and len(pts) >= 3:
        poly = pts
    else:
        return None
    arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    rect = cv2.minAreaRect(arr)
    if rect[1][0] < 1.0 or rect[1][1] < 1.0:
        return None
    return cv2.boxPoints(rect)


def write_detect_label(src_label, dst_label):
    rows = []
    if os.path.exists(src_label):
        for line in open(src_label, encoding='utf-8'):
            p = line.split()
            if len(p) < 5:
                continue
            cid = int(float(p[0]))
            if cid not in DET_REMAP:
                continue
            rows.append(f'{DET_REMAP[cid]} ' + ' '.join(p[1:5]))
    with open(dst_label, 'w', encoding='utf-8') as f:
        if rows:
            f.write('\n'.join(rows) + '\n')
    return len(rows)


def write_obb_label(json_path, dst_label, width, height):
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)
    rows = []
    for shape in data.get('shapes', []):
        label = shape.get('label')
        if label not in OBB_NAMES:
            continue
        poly = shape_to_poly(shape)
        if poly is None:
            continue
        poly[:, 0] = np.clip(poly[:, 0], 0, width - 1)
        poly[:, 1] = np.clip(poly[:, 1], 0, height - 1)
        rect = cv2.minAreaRect(poly)
        if rect[1][0] * rect[1][1] < 4.0:
            continue
        norm = poly / np.array([width, height], dtype=np.float32)
        rows.append(f'{OBB_NAMES.index(label)} ' + ' '.join(f'{v:.6f}' for v in norm.reshape(-1)))
    with open(dst_label, 'w', encoding='utf-8') as f:
        if rows:
            f.write('\n'.join(rows) + '\n')
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=r'D:/task_yolo/考核任务数据/螺母对角拧紧')
    ap.add_argument('--out', default=r'D:/task_yolo/task4/data')
    args = ap.parse_args()

    json_dir = os.path.join(args.src, 'train', 'labels', 'label_wrench_dot')
    items = []
    for split in ('train', 'valid', 'test'):
        img_dir = os.path.join(args.src, split, 'images')
        lab_dir = os.path.join(args.src, split, 'labels')
        for fn in sorted(os.listdir(img_dir)):
            if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img = os.path.join(img_dir, fn)
            meta = parse_meta(img)
            stem = os.path.splitext(fn)[0]
            items.append(dict(img=img, stem=stem, src_label=os.path.join(lab_dir, stem + '.txt'),
                              src_split=split, fam=family(meta), clip=clip_of(meta),
                              json=os.path.join(json_dir, stem + '.json'), **meta))

    # ---------------- detect dataset ----------------
    det_root = os.path.join(args.out, 'detect')
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(det_root, 'labels', split), exist_ok=True)
    stats = {s: Counter() for s in ('train', 'val', 'test')}
    split_rows = []
    for it in items:
        # whole-family split: train=1080p_noM, val=1080p_M, test=720p
        split = {'video_1080p_noM': 'train', 'video_1080p_M': 'val', 'video_720p': 'test'}[it['fam']]
        dst_img = os.path.join(det_root, 'images', split, it['stem'] + '.jpg')
        dst_lab = os.path.join(det_root, 'labels', split, it['stem'] + '.txt')
        link_or_copy(it['img'], dst_img)
        n = write_detect_label(it['src_label'], dst_lab)
        stats[split]['images'] += 1
        stats[split]['boxes'] += n
        split_rows.append([it['stem'], it['fam'], it['clip'] or '', 'detect', split, n])

    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(det_root, 'labels', split), exist_ok=True)
    det_yaml = os.path.join(det_root, 'data.yaml')
    with open(det_yaml, 'w', encoding='utf-8') as f:
        f.write(f'path: "{det_root.replace(chr(92), "/")}"\n')
        f.write('train: "images/train"\nval: "images/val"\ntest: "images/test"\n')
        f.write(f'nc: {len(DET_NAMES)}\nnames:\n')
        for i, n in enumerate(DET_NAMES):
            f.write(f'  {i}: {n}\n')

    # ---------------- obb dataset ----------------
    obb_root = os.path.join(args.out, 'obb')
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(obb_root, 'labels', split), exist_ok=True)
    obb_stats = {s: Counter() for s in ('train', 'val', 'test')}
    obb_missing_json = []
    for it in items:
        if not os.path.exists(it['json']):
            if it['fam'] == 'video_720p':
                obb_missing_json.append(it['stem'])
            continue
        split = {'video_1080p_noM': 'train', 'video_1080p_M': 'val', 'video_720p': 'test'}[it['fam']]
        dst_img = os.path.join(obb_root, 'images', split, it['stem'] + '.jpg')
        dst_lab = os.path.join(obb_root, 'labels', split, it['stem'] + '.txt')
        link_or_copy(it['img'], dst_img)
        n = write_obb_label(it['json'], dst_lab, it['w'], it['h'])
        obb_stats[split]['images'] += 1
        obb_stats[split]['boxes'] += n
        split_rows.append([it['stem'], it['fam'], it['clip'] or '', 'obb', split, n])

    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(obb_root, 'labels', split), exist_ok=True)
    obb_yaml = os.path.join(obb_root, 'data.yaml')
    with open(obb_yaml, 'w', encoding='utf-8') as f:
        f.write(f'path: "{obb_root.replace(chr(92), "/")}"\n')
        f.write('train: "images/train"\nval: "images/val"\ntest: "images/test"\n')
        f.write(f'nc: {len(OBB_NAMES)}\nnames:\n')
        for i, n in enumerate(OBB_NAMES):
            f.write(f'  {i}: {n}\n')

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'splits.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['image', 'family', 'clip', 'dataset', 'split', 'boxes'])
        wr.writerows(split_rows)

    print('DETECT', {k: dict(v) for k, v in stats.items()})
    print('OBB   ', {k: dict(v) for k, v in obb_stats.items()})
    print('720 frames without OBB json:', len(obb_missing_json))
    print('detect yaml:', det_yaml)
    print('obb yaml   :', obb_yaml)


if __name__ == '__main__':
    main()
