# -*- coding: utf-8 -*-
"""Load dataset annotations as 'oracle observations' for debugging the temporal logic."""
import csv
import json
import os

import cv2
import numpy as np
from PIL import Image

SRC = r'D:/task_yolo/考核任务数据/螺母对角拧紧'
JSON_DIR = os.path.join(SRC, 'train', 'labels', 'label_wrench_dot')


DEFAULT_MANIFEST = r'D:/task_yolo/task4/data/videos/test_720_manifest.csv'


def collect_manifest(video_name, path=None):
    path = path or DEFAULT_MANIFEST
    rows = []
    with open(path, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['video'] == video_name:
                rows.append(r)
    return rows


def _src_path(stem, split):
    return os.path.join(SRC, split, 'images', stem + '.jpg')


def _label_path(stem, split):
    return os.path.join(SRC, split, 'labels', stem + '.txt')


def load_labels(stem, split, width, height):
    nuts, wrenches, hands = [], [], []
    p = _label_path(stem, split)
    if os.path.exists(p):
        for line in open(p, encoding='utf-8'):
            v = line.split()
            if len(v) < 5:
                continue
            cid = int(float(v[0]))
            cx, cy, bw, bh = map(float, v[1:5])
            x1 = (cx - bw / 2) * width; y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width; y2 = (cy + bh / 2) * height
            box = [x1, y1, x2, y2]
            if cid == 1:
                nuts.append(dict(xy=(cx * width, cy * height), box=box))
            elif cid == 10:
                wrenches.append(dict(box=box, xy=((x1 + x2) / 2, (y1 + y2) / 2)))
            elif cid == 0:
                hands.append(dict(box=box))
    return nuts, wrenches, hands


def load_json(stem, width, height):
    """Return dots and heads from the labelme file (pixel coords)."""
    dots, heads = [], []
    p = os.path.join(JSON_DIR, stem + '.json')
    if not os.path.exists(p):
        return dots, heads
    with open(p, encoding='utf-8') as f:
        data = json.load(f)
    for s in data.get('shapes', []):
        label = s.get('label')
        pts = np.asarray(s.get('points', []), dtype=np.float64)
        if len(pts) == 0:
            continue
        if label == 'valve_dot':
            if s.get('shape_type') == 'rectangle' and len(pts) >= 2:
                (x1, y1), (x2, y2) = pts[0], pts[1]
                xy = ((x1 + x2) / 2, (y1 + y2) / 2)
            else:
                xy = tuple(pts.mean(axis=0))
            dots.append(dict(xy=xy, conf=1.0))
        elif label == 'wrench_head':
            if s.get('shape_type') == 'rectangle' and len(pts) >= 2:
                (x1, y1), (x2, y2) = pts[0], pts[1]
                quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
            else:
                rect = cv2.minAreaRect(pts.astype(np.float32))
                quad = cv2.boxPoints(rect).astype(np.float64)
            heads.append(dict(xy=tuple(quad.mean(axis=0)), quad=quad, conf=1.0))
    return dots, heads


def load_observations(stem, split, width=1280, height=720):
    nuts, wrenches, hands = load_labels(stem, split, width, height)
    dots, heads = load_json(stem, width, height)
    from geometry import angle_of_long_edge
    for h in heads:
        h['angle'] = angle_of_long_edge(h['quad'])
    return dict(dots=dots, heads=heads, nuts=nuts, wrenches=wrenches, hands=hands,
                frame_size=(width, height))


def read_image(stem, split):
    p = _src_path(stem, split)
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def iter_video(video_name, manifest=None):
    """Yield (frame, observations, manifest_row) in temporal order."""
    for r in collect_manifest(video_name, manifest):
        frame = read_image(r['stem'], r['src_split'])
        obs = load_observations(r['stem'], r['src_split'])
        yield frame, obs, r
