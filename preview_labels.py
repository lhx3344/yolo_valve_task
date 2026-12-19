# -*- coding: utf-8 -*-
"""Draw YOLO labels on images for quick visual inspection."""
import argparse
import os
import sys

import cv2
import numpy as np

CLASSES = ['hand', 'nut', 'plastic_cover', 'shutoff_valve', 'shutoff_valve_part',
           'spring_1', 'spring_2', 'valve_body', 'valve_cover', 'valve_sleeve', 'wrench']

# distinct BGR colors per class
COLORS = [
    (60, 60, 220),    # hand - red
    (0, 220, 255),    # nut - yellow
    (255, 160, 0),    # plastic_cover - blue-ish
    (0, 200, 0),      # shutoff_valve - green
    (200, 0, 200),    # shutoff_valve_part - magenta
    (255, 255, 0),    # spring_1 - cyan
    (0, 128, 255),    # spring_2 - orange
    (128, 0, 255),    # valve_body - purple-pink
    (255, 0, 128),    # valve_cover - violet
    (0, 255, 128),    # valve_sleeve - spring green
    (0, 0, 255),      # wrench - pure red
]


def draw(img, label_path):
    h, w = img.shape[:2]
    if not os.path.exists(label_path):
        return img, 0
    thick = max(2, round(min(h, w) / 400))
    font_scale = max(0.5, min(h, w) / 1600)
    n = 0
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            color = COLORS[cid % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

            name = CLASSES[cid] if cid < len(CLASSES) else str(cid)
            text = f'{name}'
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            # place label above the box unless there's no room, then inside
            ty = y1 - 4 if y1 - th - base - 4 > 0 else y1 + th + 4
            cv2.rectangle(img, (x1, ty - th - base), (x1 + tw + 4, ty + base), color, -1)
            cv2.putText(img, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (0, 0, 0), 1, cv2.LINE_AA)
            n += 1
    return img, n


def imread_u(path):
    """cv2.imread fails on non-ASCII paths on Windows; decode from bytes instead."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buf.tofile(path)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--count', type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    if not files:
        sys.exit('no images found')
    # evenly sample across the list for variety
    idxs = np.linspace(0, len(files) - 1, min(args.count, len(files))).astype(int)
    for i in idxs:
        fn = files[i]
        img = imread_u(os.path.join(args.images, fn))
        if img is None:
            print('skip unreadable:', fn)
            continue
        label = os.path.join(args.labels, os.path.splitext(fn)[0] + '.txt')
        out_img, n = draw(img, label)
        dst = os.path.join(args.out, 'vis_' + fn)
        imwrite_u(dst, out_img)
        print(f'{dst}  boxes={n}')


if __name__ == '__main__':
    main()
