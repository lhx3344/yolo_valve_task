# -*- coding: utf-8 -*-
"""Render operation key-frames and contact sheets for visual sequence checking."""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from event_logic import TemporalConfig
from pipeline import Pipeline
from models import ModelBundle

ROOT = r'D:/task_yolo/task4'
FONT_PATH = r'C:/Windows/Fonts/msyh.ttc'


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def get_manifest(video, path=None):
    path = path or os.path.join(ROOT, 'data/videos/test_720_manifest.csv')
    rows = [r for r in csv.DictReader(open(path, encoding='utf-8-sig')) if r['video'] == video]
    return rows


def draw_state(img, st, title):
    out = img.copy()
    quad = st['quad']
    if quad is not None:
        q = quad.astype(np.int32)
        cv2.polylines(out, [q], True, (0, 255, 255), 2, cv2.LINE_AA)
        for k in range(4):
            cv2.circle(out, tuple(q[k]), 6, (0, 255, 0), -1)
            cv2.putText(out, f'N{k+1}', tuple(q[k] + np.array([8, -8])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    for n in st['obs']['nuts']:
        box = [int(v) for v in n['box']]
        cv2.rectangle(out, (box[0], box[1]), (box[2], box[3]), (0, 220, 220), 1)
    for h in st['obs']['heads']:
        if h.get('quad') is not None:
            cv2.polylines(out, [np.asarray(h['quad']).astype(np.int32)], True,
                          (0, 160, 255), 2, cv2.LINE_AA)
    if st.get('head_xy') is not None:
        p = tuple(np.round(st['head_xy']).astype(int))
        cv2.circle(out, p, 22, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(out, f"ENGAGED N{st['label']+1}", (p[0] + 26, p[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 46), (0, 0, 0), -1)
    cv2.putText(out, title, (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)
    return out


def tile_with_caption(img, caption, size=(960, 540), cap_h=52):
    im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    im = cv2.copyMakeBorder(im, cap_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    cv2.putText(im, caption, (12, cap_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video-name', default='test_720_clipB_part1')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'outputs', 'screenshots'))
    ap.add_argument('--tag', default='part1')
    ap.add_argument('--zoom', type=float, default=1.8)
    ap.add_argument('--manifest', default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    video_path = os.path.join(ROOT, 'data/videos', args.video_name + '.mp4')
    frames = read_video(video_path)
    rows = get_manifest(args.video_name, args.manifest)
    bundle = ModelBundle(os.path.join(ROOT, 'runs/detect_1280/weights/best.pt'),
                         os.path.join(ROOT, 'runs/obb_1280/weights/best.pt'),
                         imgsz=1280, det_conf=0.25, obb_conf=0.15,
                         det_tta=True)
    obs = [bundle.detect(fr) for fr in frames]
    pipe = Pipeline(TemporalConfig(), dot_fallback=False)
    result = pipe.analyze(iter(obs))
    runs = result['runs']
    print('sequence', [x + 1 for x in result['sequence']], result['verdict'])

    tiles = []
    for i, r in enumerate(runs):
        cand = [t for t in range(r['start'], r['end'] + 1)
                if result['states'][t]['dist'] is not None]
        t = min(cand, key=lambda x: result['states'][x]['dist']) if cand else (r['start'] + r['end']) // 2
        st = result['states'][t]
        M = rows[t]['M'] if t < len(rows) else ''
        cap = (f"PASS {1 if i < 4 else 2}  OP{i+1}  N{r['nut']+1}  "
               f"frame {t}  M={M}  {r['direction']} {r['accum_deg']:.0f}deg")
        full = draw_state(frames[t], st, cap)
        path = os.path.join(args.out_dir, f"{args.tag}_op{i+1}_N{r['nut']+1}_f{t}.jpg")
        cv2.imencode('.jpg', full, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(path)
        # zoom around engaged head
        if st.get('head_xy') is not None:
            hx, hy = st['head_xy']
            half = 190
            x0 = max(0, int(hx - half)); x1 = min(full.shape[1], int(hx + half))
            y0 = max(0, int(hy - half)); y1 = min(full.shape[0], int(hy + half))
            crop = full[y0:y1, x0:x1]
            crop = cv2.resize(crop, None, fx=args.zoom, fy=args.zoom,
                              interpolation=cv2.INTER_CUBIC)
            zpath = os.path.join(args.out_dir, f"{args.tag}_op{i+1}_N{r['nut']+1}_zoom.jpg")
            cv2.imencode('.jpg', crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(zpath)
        tiles.append((full, cap, r['nut'] + 1, t))

    # contact sheets
    def sheet(items, cols, size, name, title):
        cell_w, cell_h = size
        cap_h = 52
        rows_n = int(np.ceil(len(items) / cols))
        canvas = Image.new('RGB', (cols * cell_w, rows_n * (cell_h + cap_h) + 60), (10, 10, 10))
        d = ImageDraw.Draw(canvas)
        d.text((16, 12), title, font=font(30), fill=(255, 255, 255))
        for idx, (img, cap, nut, t) in enumerate(items):
            im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            im = cv2.copyMakeBorder(im, cap_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(im, cap, (10, cap_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 2, cv2.LINE_AA)
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            x = (idx % cols) * cell_w
            y = 60 + (idx // cols) * (cell_h + cap_h)
            canvas.paste(pil, (x, y))
        path = os.path.join(args.out_dir, name)
        canvas.save(path, quality=92)
        print('wrote', path)

    seen = set(); first_tiles = []
    for t in tiles:
        if t[2] not in seen:
            seen.add(t[2]); first_tiles.append(t)
    sheet(first_tiles[:4], 2, (960, 540), f'{args.tag}_first_pass_4up.jpg',
          'First occurrence: ' + ' -> '.join(f'N{t[2]}' for t in first_tiles[:4]))
    if len(tiles) > 4:
        sheet(tiles, 4, (640, 360), f'{args.tag}_all_ops_8up.jpg',
              'All detected operations (temporal order)')
    print('individual frames:', len(tiles), 'in', args.out_dir)


if __name__ == '__main__':
    main()
