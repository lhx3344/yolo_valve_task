# -*- coding: utf-8 -*-
"""Build a 2-class valve anchor dataset (valve_body, valve_cover) from original labels.

Split follows the same video-family rule as the other task4 datasets.
"""
import os
import re
import shutil

import numpy as np
from PIL import Image

SRC = r'D:/task_yolo/考核任务数据/螺母对角拧紧'
OUT = r'D:/task_yolo/task4/data/valve'
NAME_RE = re.compile(r'frame_(\d+)(?:_(\d+))?_jpg\.rf\.', re.IGNORECASE)
REMAP = {7: 0, 8: 1}  # valve_body, valve_cover


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(OUT, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUT, 'labels', split), exist_ok=True)
    counts = {}
    for src_split in ('train', 'valid', 'test'):
        img_dir = os.path.join(SRC, src_split, 'images')
        lab_dir = os.path.join(SRC, src_split, 'labels')
        for fn in sorted(os.listdir(img_dir)):
            if not fn.lower().endswith('.jpg'):
                continue
            stem = os.path.splitext(fn)[0]
            with Image.open(os.path.join(img_dir, fn)) as im:
                w, h = im.size
            m = NAME_RE.search(fn)
            N = int(m.group(1)); M = m.group(2) is not None
            fam = 'video_720p' if w <= 1280 else ('video_1080p_M' if M else 'video_1080p_noM')
            split = {'video_1080p_noM': 'train', 'video_1080p_M': 'val', 'video_720p': 'test'}[fam]
            rows = []
            lab = os.path.join(lab_dir, stem + '.txt')
            if os.path.exists(lab):
                for line in open(lab, encoding='utf-8'):
                    v = line.split()
                    if len(v) < 5:
                        continue
                    cid = int(float(v[0]))
                    if cid in REMAP:
                        rows.append(f'{REMAP[cid]} ' + ' '.join(v[1:5]))
            dst = os.path.join(OUT, 'images', split, stem + '.jpg')
            link_or_copy(os.path.join(img_dir, fn), dst)
            with open(os.path.join(OUT, 'labels', split, stem + '.txt'), 'w', encoding='utf-8') as f:
                if rows:
                    f.write('\n'.join(rows) + '\n')
            counts[split] = counts.get(split, 0) + (1 if rows else 0)
    yaml = f'''path: "{OUT.replace(chr(92), "/")}"
train: "images/train"
val: "images/val"
test: "images/test"
nc: 2
names:
  0: valve_body
  1: valve_cover
'''
    open(os.path.join(OUT, 'data.yaml'), 'w', encoding='utf-8').write(yaml)
    print('positive images per split:', counts)


if __name__ == '__main__':
    main()
