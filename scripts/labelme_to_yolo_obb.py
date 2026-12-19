# -*- coding: utf-8 -*-
"""Convert labelme JSON (wrench_head / valve_dot) into a standalone YOLO-OBB dataset.

Output layout (original dataset is left untouched):

    <out>/
      images/train/*.jpg      hardlinks to source images (copy fallback)
      images/val/*.jpg
      labels/train/*.txt      YOLO-OBB: class x1 y1 x2 y2 x3 y3 x4 y4 (normalized)
      labels/val/*.txt
      data.yaml
      split.csv
      preview/*.jpg           rendered overlays for a quick visual check

Split is by whole video family (frame_N vs frame_N_M + resolution), never by
random frame, to avoid temporal leakage between train and val.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys

import cv2
import numpy as np

CLASSES = ['wrench_head', 'valve_dot']
COLORS = [(0, 220, 255), (0, 200, 0)]  # BGR

NAME_RE = re.compile(r'frame_(\d+)(?:_(\d+))?_jpg\.rf\.', re.IGNORECASE)


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)
    return ok


def group_of(width, height, has_m):
    """Coarse acquisition family. Each family is one camera/video set."""
    if width <= 1280:
        return 'video_720p'
    return 'video_1080p_M' if has_m else 'video_1080p_noM'


def shape_to_poly(shape):
    """Return 4 corner points in pixel coords, or None if not convertible."""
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
    rect = cv2.minAreaRect(arr)          # order-independent, returns proper corners
    (cx, cy), (w, h), _ = rect
    if w < 1.0 or h < 1.0:
        return None
    return cv2.boxPoints(rect)           # 4x2 float32


def convert_json(path, width, height):
    """Return (lines, counts, skipped)."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    lines = []
    counts = {c: 0 for c in CLASSES}
    skipped = 0
    for shape in data.get('shapes', []):
        label = shape.get('label')
        if label not in CLASSES:
            skipped += 1
            continue
        poly = shape_to_poly(shape)
        if poly is None:
            skipped += 1
            continue
        poly[:, 0] = np.clip(poly[:, 0], 0, width - 1)
        poly[:, 1] = np.clip(poly[:, 1], 0, height - 1)
        # degenerate after clipping?
        rect = cv2.minAreaRect(poly)
        if rect[1][0] * rect[1][1] < 4.0:
            skipped += 1
            continue
        norm = poly / np.array([width, height], dtype=np.float32)
        coords = ' '.join(f'{v:.6f}' for v in norm.reshape(-1))
        lines.append(f'{CLASSES.index(label)} {coords}')
        counts[label] += 1
    return lines, counts, skipped


def choose_val_group(groups, val_frac):
    """Pick a whole family whose size is closest to val_frac, skip families > 45%."""
    total = sum(groups.values())
    candidates = {g: n for g, n in groups.items() if n / total <= 0.45}
    if not candidates:
        candidates = groups
    return min(candidates, key=lambda g: abs(candidates[g] / total - val_frac))


def link_or_copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json-dir', required=True)
    ap.add_argument('--images-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-frac', type=float, default=0.15)
    ap.add_argument('--copy', action='store_true', help='copy images instead of hardlink')
    ap.add_argument('--preview', type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_img = {s: os.path.join(args.out, 'images', s) for s in ('train', 'val')}
    out_lab = {s: os.path.join(args.out, 'labels', s) for s in ('train', 'val')}
    for d in list(out_img.values()) + list(out_lab.values()) + [os.path.join(args.out, 'preview')]:
        os.makedirs(d, exist_ok=True)

    names = sorted(f for f in os.listdir(args.json_dir) if f.lower().endswith('.json'))
    if not names:
        sys.exit('no json files found')

    # First pass: read metadata, determine families.
    meta = []
    for fn in names:
        p = os.path.join(args.json_dir, fn)
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        w, h = int(d.get('imageWidth', 0)), int(d.get('imageHeight', 0))
        m = NAME_RE.search(fn)
        n, mm = (int(m.group(1)), m.group(2)) if m else (None, None)
        grp = group_of(w, h, mm is not None)
        meta.append(dict(fn=fn, stem=os.path.splitext(fn)[0], w=w, h=h,
                         group=grp, frame=n, m=mm))

    groups = {}
    for x in meta:
        groups[x['group']] = groups.get(x['group'], 0) + 1
    val_group = choose_val_group(groups, args.val_frac)
    print('families:', groups)
    print('val family:', val_group)

    manifest = []
    totals = {s: {c: 0 for c in CLASSES} for s in ('train', 'val')}
    img_count = {'train': 0, 'val': 0}
    skipped_total = 0
    missing_img = []
    size_mismatch = []

    for x in meta:
        split = 'val' if x['group'] == val_group else 'train'
        src_img = os.path.join(args.images_dir, x['stem'] + '.jpg')
        if not os.path.exists(src_img):
            # try original extension from json imagePath
            missing_img.append(x['stem'])
            continue
        lines, counts, skipped = convert_json(
            os.path.join(args.json_dir, x['fn']), x['w'], x['h'])
        skipped_total += skipped

        dst_img = os.path.join(out_img[split], x['stem'] + '.jpg')
        if args.copy:
            shutil.copy2(src_img, dst_img)
        else:
            link_or_copy(src_img, dst_img)
        with open(os.path.join(out_lab[split], x['stem'] + '.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
            if lines:
                f.write('\n')

        img_count[split] += 1
        for c, v in counts.items():
            totals[split][c] += v
        manifest.append([x['stem'], x['group'], split,
                         counts['wrench_head'], counts['valve_dot']])

    with open(os.path.join(args.out, 'split.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(['image', 'group', 'split', 'wrench_head', 'valve_dot'])
        wr.writerows(manifest)

    yaml = (
        f'path: "{os.path.abspath(args.out).replace(chr(92), "/")}"\n'
        'train: "images/train"\n'
        'val: "images/val"\n'
        'nc: 2\n'
        'names:\n'
        '  0: wrench_head\n'
        '  1: valve_dot\n'
    )
    with open(os.path.join(args.out, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(yaml)

    # Preview a few per split.
    for split in ('train', 'val'):
        stems = [r[0] for r in manifest if r[2] == split]
        step = max(1, len(stems) // max(1, args.preview // 2))
        for stem in stems[::step][:max(1, args.preview // 2)]:
            img = imread_u(os.path.join(out_img[split], stem + '.jpg'))
            if img is None:
                continue
            h, w = img.shape[:2]
            lab = os.path.join(out_lab[split], stem + '.txt')
            for line in open(lab, encoding='utf-8'):
                parts = line.split()
                if len(parts) < 9:
                    continue
                cid = int(float(parts[0]))
                vals = np.array([float(v) for v in parts[1:9]]).reshape(4, 2)
                poly = (vals * [w, h]).astype(np.int32)
                color = COLORS[cid % len(COLORS)]
                cv2.polylines(img, [poly], True, color, 3, cv2.LINE_AA)
                cx, cy = poly.mean(axis=0).astype(int)
                cv2.putText(img, CLASSES[cid], (cx + 4, cy - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            dst = os.path.join(args.out, 'preview', f'{split}_{stem}.jpg')
            imwrite_u(dst, img)

    print('images:', img_count)
    print('shapes:', totals)
    print('skipped shapes:', skipped_total)
    if missing_img:
        print('MISSING IMAGES:', len(missing_img), missing_img[:5])
    print('out:', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
