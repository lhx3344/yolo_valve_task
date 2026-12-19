# -*- coding: utf-8 -*-
"""Build a YOLO-pose dataset from dot_judge points + existing wrench_head OBBs.

Keypoints: 0=tip1, 1=tip2, 2=center (jaw interior center).
Tip order is canonicalised geometrically (not by the annotator's click order):
  inward = center - midpoint(tip1, tip2)   (mouth -> jaw throat)
  project both tips on the perpendicular axis; the negative side becomes tip1.
This keeps training consistent even though the manual tip1/tip2 order is mixed.

Split (same video-family policy as detection/OBB):
  1920 frame_N    -> train
  1920 frame_N_M  -> val
  1280            -> test

Output: data/pose/{images,labels}/{train,val,test}, data/pose/data.yaml
"""
import argparse
import json
import os
import re

import cv2
import numpy as np

BASE = r'D:/task_yolo/考核任务数据/螺母对角拧紧'
DOT_DIR = os.path.join(BASE, 'train', 'labels', 'dot_judge')
HEAD_DIR = os.path.join(BASE, 'train', 'labels', 'label_wrench_dot')
ROOT = r'D:/task_yolo/task4'
OUT = os.path.join(ROOT, 'data', 'pose')
NAME_RE = re.compile(r'frame_(\d+)(?:_(\d+))?_jpg\.rf\.')


def find_image(stem):
    for split in ('train', 'valid', 'test'):
        p = os.path.join(BASE, split, 'images', stem + '.jpg')
        if os.path.exists(p):
            return p, split
    return None, None


def head_polys(stem):
    p = os.path.join(HEAD_DIR, stem + '.json')
    if not os.path.exists(p):
        return []
    j = json.load(open(p, encoding='utf-8'))
    out = []
    for s in j['shapes']:
        if s['label'] != 'wrench_head':
            continue
        pts = np.array(s['points'], dtype=np.float64)
        if s['shape_type'] == 'rectangle':
            (x1, y1), (x2, y2) = pts[:2]
            poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        else:
            poly = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(np.float64)
        out.append(poly)
    return out


def group_points(j, heads):
    groups = [dict() for _ in heads]
    for s in j['shapes']:
        pt = np.array(s['points'][0], dtype=np.float64)
        best_i, best_score = None, -1e9
        for i, poly in enumerate(heads):
            d = cv2.pointPolygonTest(poly.astype(np.float32), (float(pt[0]), float(pt[1])), True)
            score = d if d >= 0 else -abs(d) * 0.5
            if score > best_score:
                best_score, best_i = score, i
        if best_i is not None and best_score > -40:
            old = groups[best_i].get(s['label'])
            # keep the point closest to the head centre if duplicated
            if old is None or np.linalg.norm(pt - heads[best_i].mean(axis=0)) < \
                    np.linalg.norm(old - heads[best_i].mean(axis=0)):
                groups[best_i][s['label']] = pt
    return groups


def canonical_tips(p1, p2, pc):
    mid = (p1 + p2) / 2
    inward = pc - mid
    if np.linalg.norm(inward) < 3.0:
        # centre is effectively a midpoint: fall back to a deterministic image order
        if (p1[1], p1[0]) <= (p2[1], p2[0]):
            return p1, p2
        return p2, p1
    u = inward / np.linalg.norm(inward)
    v = np.array([-u[1], u[0]])  # 90 deg CCW in image coordinates
    s1 = np.dot(p1 - mid, v)
    s2 = np.dot(p2 - mid, v)
    return (p1, p2) if s1 <= s2 else (p2, p1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)

    stats = {s: dict(images=0, instances=0, skipped=0) for s in ('train', 'val', 'test')}
    files = sorted(f for f in os.listdir(DOT_DIR) if f.endswith('.json'))
    for fn in files:
        stem = os.path.splitext(fn)[0]
        img_path, src_split = find_image(stem)
        if not img_path:
            continue
        heads = head_polys(stem)
        if not heads:
            continue
        j = json.load(open(os.path.join(DOT_DIR, fn), encoding='utf-8'))
        groups = group_points(j, heads)
        H, W = j.get('imageHeight', 0), j.get('imageWidth', 0)
        if not H or not W:
            im = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            H, W = im.shape[:2]
        # video-family split
        if W <= 1280:
            split = 'test'
        else:
            m = NAME_RE.search(stem)
            split = 'val' if (m and m.group(2)) else 'train'

        lines = []
        for poly, g in zip(heads, groups):
            if not all(k in g for k in ('tip1', 'tip2', 'center')):
                stats[split]['skipped'] += 1
                continue
            p1, p2 = canonical_tips(g['tip1'], g['tip2'], g['center'])
            pc = g['center']
            pts = np.array([p1, p2, pc], dtype=np.float64)
            x1, y1 = poly[:, 0].min(), poly[:, 1].min()
            x2, y2 = poly[:, 0].max(), poly[:, 1].max()
            # bbox must contain all keypoints
            x1 = min(x1, pts[:, 0].min()) - 2; y1 = min(y1, pts[:, 1].min()) - 2
            x2 = max(x2, pts[:, 0].max()) + 2; y2 = max(y2, pts[:, 1].max()) + 2
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 2 or bh < 2:
                stats[split]['skipped'] += 1
                continue
            cx, cy = x1 + bw / 2, y1 + bh / 2
            nums = [cx / W, cy / H, bw / W, bh / H]
            for pt in pts:
                nums += [pt[0] / W, pt[1] / H, 2.0]
            lines.append('0 ' + ' '.join(f'{v:.6f}' for v in nums))
        if not lines:
            continue

        dst_img = os.path.join(args.out, 'images', split, stem + '.jpg')
        if not os.path.exists(dst_img):
            try:
                os.link(img_path, dst_img)
            except OSError:
                import shutil
                shutil.copy2(img_path, dst_img)
        with open(os.path.join(args.out, 'labels', split, stem + '.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        stats[split]['images'] += 1
        stats[split]['instances'] += len(lines)

    yaml = f'''path: "{args.out.replace(chr(92), "/")}"
train: "images/train"
val: "images/val"
test: "images/test"
nc: 1
names:
  0: wrench_head
kpt_shape: [3, 3]
flip_idx: [1, 0, 2]
'''
    with open(os.path.join(args.out, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(yaml)
    print('stats', stats)
    print('yaml', os.path.join(args.out, 'data.yaml'))


if __name__ == '__main__':
    main()
