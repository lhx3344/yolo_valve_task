# -*- coding: utf-8 -*-
"""Build an ROI-cropped OBB dataset with hard negatives.

For every source image:
  - positive crop around the GT valve_dot quad (margin ~0.7 of quad size)
  - random background negative crop of the same size
  - optional hard-negative crop around a loose nut / idle wrench far from the valve
OBB labels are transformed into crop coordinates; negative crops get empty labels.
"""
import argparse
import os
import random
import shutil

import cv2
import numpy as np

ROOT = r'D:/task_yolo/task4'
OBB = os.path.join(ROOT, 'data', 'obb')
DET = os.path.join(ROOT, 'data', 'detect')


def parse_obb(path, w, h):
    items = []
    if not os.path.exists(path):
        return items
    for line in open(path, encoding='utf-8'):
        v = line.split()
        if len(v) < 9:
            continue
        cls = int(float(v[0]))
        pts = np.array([float(x) for x in v[1:9]]).reshape(4, 2) * [w, h]
        items.append((cls, pts))
    return items


def parse_det(path, w, h):
    items = []
    if not os.path.exists(path):
        return items
    for line in open(path, encoding='utf-8'):
        v = line.split()
        if len(v) < 5:
            continue
        cls = int(float(v[0]))
        cx, cy, bw, bh = map(float, v[1:5])
        box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h])
        items.append((cls, box))
    return items


def crop_and_labels(img, items, x0, y0, x1, y1):
    """Crop image and transform OBB labels; return crop and label rows."""
    wc, hc = x1 - x0, y1 - y0
    crop = img[y0:y1, x0:x1]
    rows = []
    for cls, pts in items:
        p = pts - np.array([x0, y0], dtype=np.float64)
        center = p.mean(axis=0)
        if not (0 <= center[0] < wc and 0 <= center[1] < hc):
            continue
        p[:, 0] = np.clip(p[:, 0], 0, wc - 1)
        p[:, 1] = np.clip(p[:, 1], 0, hc - 1)
        rect = cv2.minAreaRect(p.astype(np.float32))
        if rect[1][0] * rect[1][1] < 4:
            continue
        q = cv2.boxPoints(rect) / np.array([wc, hc], dtype=np.float64)
        rows.append(f'{cls} ' + ' '.join(f'{v:.6f}' for v in q.reshape(-1)))
    return crop, rows


def overlaps_target(x0, y0, x1, y1, items):
    for _, pts in items:
        c = pts.mean(axis=0)
        if x0 <= c[0] < x1 and y0 <= c[1] < y1:
            return True
    return False


def save(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok:
        buf.tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'obb_roi'))
    ap.add_argument('--margin', type=float, default=0.7)
    ap.add_argument('--neg-per-pos', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)

    stats = {}
    for split in ('train', 'val', 'test'):
        img_dir = os.path.join(OBB, 'images', split)
        lab_dir = os.path.join(OBB, 'labels', split)
        stems = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith('.jpg'))
        n_pos = n_neg = n_box = 0
        for stem in stems:
            img_path = os.path.join(img_dir, stem + '.jpg')
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            items = parse_obb(os.path.join(lab_dir, stem + '.txt'), w, h)
            dots = [p for c, p in items if c == 1]
            if len(dots) < 2:
                continue
            pts = np.concatenate(dots, axis=0)
            qx1, qy1 = pts.min(axis=0)
            qx2, qy2 = pts.max(axis=0)
            pad = args.margin * max(qx2 - qx1, qy2 - qy1)
            x0 = int(max(0, qx1 - pad)); y0 = int(max(0, qy1 - pad))
            x1 = int(min(w, qx2 + pad)); y1 = int(min(h, qy2 + pad))
            if x1 - x0 < 64 or y1 - y0 < 64:
                continue
            crop, rows = crop_and_labels(img, items, x0, y0, x1, y1)
            if not rows:
                continue
            name = stem + '_roi'
            save(os.path.join(args.out, 'images', split, name + '.jpg'), crop)
            with open(os.path.join(args.out, 'labels', split, name + '.txt'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(rows) + '\n')
            n_pos += 1
            n_box += len(rows)

            # random background negatives
            cw, ch = x1 - x0, y1 - y0
            made = 0
            tries = 0
            while made < args.neg_per_pos and tries < 20:
                tries += 1
                nx0 = rng.randint(0, max(0, w - cw)); ny0 = rng.randint(0, max(0, h - ch))
                nx1, ny1 = nx0 + cw, ny0 + ch
                if overlaps_target(nx0, ny0, nx1, ny1, items):
                    continue
                nname = stem + f'_neg{made}'
                save(os.path.join(args.out, 'images', split, nname + '.jpg'),
                     img[ny0:ny1, nx0:nx1])
                open(os.path.join(args.out, 'labels', split, nname + '.txt'), 'w').close()
                n_neg += 1
                made += 1

            # hard negatives: loose nut / idle wrench far from the valve
            det = parse_det(os.path.join(DET, 'labels', split, stem + '.txt'), w, h)
            for cls, box in det:
                if cls not in (1, 2):  # nut, wrench
                    continue
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                d = np.hypot(cx - (qx1 + qx2) / 2, cy - (qy1 + qy2) / 2)
                if d < 0.8 * max(qx2 - qx1, qy2 - qy1):
                    continue
                bw, bh = box[2] - box[0], box[3] - box[1]
                pad2 = 0.6 * max(bw, bh)
                hx0 = int(max(0, box[0] - pad2)); hy0 = int(max(0, box[1] - pad2))
                hx1 = int(min(w, box[2] + pad2)); hy1 = int(min(h, box[3] + pad2))
                if hx1 - hx0 < 64 or hy1 - hy0 < 64:
                    continue
                if overlaps_target(hx0, hy0, hx1, hy1, items):
                    continue
                nname = stem + f'_hard_{int(cls)}_{int(cx)}'
                save(os.path.join(args.out, 'images', split, nname + '.jpg'), img[hy0:hy1, hx0:hx1])
                open(os.path.join(args.out, 'labels', split, nname + '.txt'), 'w').close()
                n_neg += 1
                break
        stats[split] = dict(pos=n_pos, neg=n_neg, boxes=n_box)

    yaml = f'''path: "{os.path.abspath(args.out).replace(chr(92), "/")}"
train: "images/train"
val: "images/val"
test: "images/test"
nc: 2
names:
  0: wrench_head
  1: valve_dot
'''
    open(os.path.join(args.out, 'data.yaml'), 'w', encoding='utf-8').write(yaml)
    print('stats', stats)
    print('wrote', os.path.join(args.out, 'data.yaml'))


if __name__ == '__main__':
    main()
