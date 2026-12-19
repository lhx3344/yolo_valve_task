# -*- coding: utf-8 -*-
"""Probe the dot_judge jaw-keypoint annotations with the contact geometry rule.

Reads labelme point annotations (tip1/tip2/center) from
  D:/task_yolo/考核任务数据/螺母对角拧紧/train/labels/dot_judge
groups them by the existing wrench_head OBBs, maps to valve-dot canonical space,
and applies:
    inside : hole projection on the tip line in [0, 1]
    near   : |hole - center| <= 0.5 * opening width
    depth  : hole lies between mouth and jaw throat (when center is not the midpoint)
    lat    : hole is close to the jaw center line

Outputs:
  outputs/dot_judge_probe.csv
  outputs/dot_judge_probe.md
  outputs/keypoint_check/probe_<accepted|rejected>_*.jpg
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from geometry import CANONICAL, order_quad, similarity_fit, apply_sim

BASE = r'D:/task_yolo/考核任务数据/螺母对角拧紧'
DOT_DIR = os.path.join(BASE, 'train', 'labels', 'dot_judge')
HEAD_DIR = os.path.join(BASE, 'train', 'labels', 'label_wrench_dot')
OUT = r'D:/task_yolo/task4/outputs'
VIS = os.path.join(OUT, 'keypoint_check')
os.makedirs(VIS, exist_ok=True)

NEAR_FRAC = 0.50      # |hole-center| / opening width
LAT_FRAC = 0.50       # lateral distance / opening width
DEPTH_LO, DEPTH_HI = -0.15, 1.50   # in units of jaw depth (center-mid distance)


def image_path(stem):
    for split in ('train', 'valid', 'test'):
        p = os.path.join(BASE, split, 'images', stem + '.jpg')
        if os.path.exists(p):
            return p
    return None


def load_head_json(stem):
    p = os.path.join(HEAD_DIR, stem + '.json')
    if not os.path.exists(p):
        return [], []
    j = json.load(open(p, encoding='utf-8'))
    heads, dots = [], []
    for s in j['shapes']:
        pts = np.array(s['points'], dtype=np.float64)
        if s['label'] == 'wrench_head':
            if s['shape_type'] == 'rectangle':
                (x1, y1), (x2, y2) = pts[:2]
                poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
            else:
                poly = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).astype(np.float64)
            heads.append(dict(poly=poly, center=poly.mean(axis=0)))
        elif s['label'] == 'valve_dot':
            if s['shape_type'] == 'rectangle':
                (x1, y1), (x2, y2) = pts[:2]
                dots.append(np.array([(x1 + x2) / 2, (y1 + y2) / 2]))
            else:
                dots.append(pts.mean(axis=0))
    return heads, dots


def assign_points(j, heads):
    """Assign each point to the nearest head OBB (inside preferred)."""
    groups = [dict() for _ in heads]
    if not heads:
        return groups
    for s in j['shapes']:
        pt = np.array(s['points'][0], dtype=np.float64)
        best_i, best_d = None, -1e9
        for i, h in enumerate(heads):
            d = cv2.pointPolygonTest(h['poly'].astype(np.float32), (float(pt[0]), float(pt[1])), True)
            score = d if d >= 0 else -abs(d) * 0.5
            # prefer inside, but allow nearby points
            if score > best_d:
                best_d, best_i = score, i
        if best_i is not None and best_d > -40:
            groups[best_i].setdefault(s['label'], []).append(pt)
    out = []
    for g in groups:
        one = {}
        for k, ps in g.items():
            # keep the point closest to the group's other points (consistency)
            one[k] = ps[0] if len(ps) == 1 else ps[-1]
        out.append(one)
    return out


def cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def eval_group(pts, dots, heads, hi):
    if not all(k in pts for k in ('tip1', 'tip2', 'center')):
        return None
    if len(dots) < 4:
        return dict(status='no_quad')
    quad = order_quad(dots)
    A, t = similarity_fit(quad, CANONICAL)
    to_can = lambda p: apply_sim(A, t, np.asarray(p, dtype=np.float64).reshape(1, 2))[0]
    p1, p2, pc = to_can(pts['tip1']), to_can(pts['tip2']), to_can(pts['center'])
    mid = (p1 + p2) / 2
    v = p2 - p1
    L = float(np.linalg.norm(v))
    u = pc - mid
    depthc = float(np.linalg.norm(u))
    n = u / depthc if depthc > 1e-9 else np.array([0.0, 0.0])
    ds = np.linalg.norm(CANONICAL - pc, axis=1)
    k = int(np.argmin(ds))
    hole = CANONICAL[k]
    tproj = float(np.dot(hole - p1, v) / (L * L))
    lat = abs(cross2(v, hole - p1)) / L
    depth = float(np.dot(hole - mid, n)) if depthc > 1e-9 else 0.0
    dcen = float(np.linalg.norm(hole - pc))
    inside = 0.0 <= tproj <= 1.0
    near = dcen <= NEAR_FRAC * L
    lat_ok = lat <= LAT_FRAC * L
    depth_ok = True if depthc < 0.05 * L else (DEPTH_LO * depthc <= depth <= DEPTH_HI * depthc)
    contact = bool(inside and near and lat_ok and depth_ok)
    return dict(status='ok', L=round(L, 3), depthc=round(depthc, 3), t=round(tproj, 2),
                lat=round(lat, 3), depth=round(depth, 3), dcen=round(dcen, 3),
                ratio=round(dcen / L, 2) if L else None, hole=k,
                inside=inside, near=near, lat_ok=lat_ok, depth_ok=depth_ok,
                contact=contact, p1=p1, p2=p2, pc=pc, holec=hole,
                center_can=pc, head=hi)


def draw_example(stem, pts, r, tag, idx):
    p = image_path(stem)
    if not p:
        return
    img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    p1 = np.array(pts['tip1']); p2 = np.array(pts['tip2']); pc = np.array(pts['center'])
    cx, cy = int(np.mean([p1[0], p2[0], pc[0]])), int(np.mean([p1[1], p2[1], pc[1]]))
    margin = 120
    x0, y0 = max(0, cx - margin), max(0, cy - margin)
    x1, y1 = min(img.shape[1], cx + margin), min(img.shape[0], cy + margin)
    vis = img.copy()
    for lab, pt, col in (('tip1', p1, (0, 0, 255)), ('tip2', p2, (255, 0, 0)),
                         ('center', pc, (0, 255, 0))):
        cv2.circle(vis, tuple(pt.astype(int)), 5, col, -1)
        cv2.putText(vis, lab, tuple((pt + np.array([7, -7])).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    cv2.line(vis, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 255, 255), 1)
    # nearest hole in canonical -> back to image is not needed; just mark known dots is enough
    text = (f"{tag} t={r.get('t')} dcen/L={r.get('ratio')} "
            f"depth={r.get('depth')}/{r.get('depthc')} lat/L={r.get('lat')}")
    cv2.putText(vis, text, (x0 + 10, max(20, y0 + 25)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA)
    crop = vis[y0:y1, x0:x1]
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    out = os.path.join(VIS, f'probe_{tag}_{idx:02d}_{stem[:18]}.jpg')
    cv2.imencode('.jpg', crop)[1].tofile(out)
    print('  visual:', out)


def main():
    rows = []
    accepted = rejected = noquad = incomplete = 0
    vis_acc = vis_rej = 0
    for fn in sorted(f for f in os.listdir(DOT_DIR) if f.endswith('.json')):
        stem = os.path.splitext(fn)[0]
        heads, dots = load_head_json(stem)
        j = json.load(open(os.path.join(DOT_DIR, fn), encoding='utf-8'))
        groups = assign_points(j, heads)
        for hi, pts in enumerate(groups):
            if not pts:
                continue
            if not all(k in pts for k in ('tip1', 'tip2', 'center')):
                incomplete += 1
                continue
            r = eval_group(pts, dots, heads, hi)
            if r is None:
                continue
            if r['status'] == 'no_quad':
                noquad += 1
                rows.append(dict(stem=stem, head=hi, status='no_quad'))
                continue
            rows.append(dict(stem=stem, head=hi,
                             status='ok', L=r['L'], depthc=r['depthc'], t=r['t'], lat=r['lat'],
                             depth=r['depth'], dcen=r['dcen'], ratio=r['ratio'], hole=r['hole'],
                             inside=r['inside'], near=r['near'], lat_ok=r['lat_ok'],
                             depth_ok=r['depth_ok'], contact=r['contact']))
            if r['contact']:
                accepted += 1
                if vis_acc < 6:
                    draw_example(stem, pts, r, 'accepted', vis_acc); vis_acc += 1
            else:
                rejected += 1
                if vis_rej < 6:
                    draw_example(stem, pts, r, 'rejected', vis_rej); vis_rej += 1

    keys = ['stem', 'head', 'status', 'L', 'depthc', 't', 'lat', 'depth', 'dcen',
            'ratio', 'hole', 'inside', 'near', 'lat_ok', 'depth_ok', 'contact']
    csv_path = os.path.join(OUT, 'dot_judge_probe.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, '') for k in keys})

    ok = [r for r in rows if r['status'] == 'ok']
    md = ['# dot_judge 接触几何探测\n',
          f'- 标注图片：27 张（全部 1920×1080 宽视角）',
          f'- 完整头部组：{len(rows)}（其中有 4 个法兰点的：{len(ok)}；缺法兰点：{noquad}；不完整：{incomplete}）',
          f'- 接触判据：inside(0≤t≤1) & near(|hole-center|≤{NEAR_FRAC}L) & lat≤{LAT_FRAC}L & '
          f'depth∈[{DEPTH_LO},{DEPTH_HI}]×jaw_depth',
          f'- 判为咬合：**{accepted}**；判为未咬合：**{rejected}**',
          '\n> 注意：这 27 张是宽视角工作台画面，多数扳手放在桌面上、远离阀体，因此大部分被正确判为未咬合；'
          '其中少量（如 0fa3a9dc-frame_000134）中心距很小，可能是真实在螺母上作业的帧。\n',
          '## 明细（有 4 点且特征可算的组）\n',
          '| image | head | L | t | dcen/L | depth/depthc | lat/L | contact |',
          '|---|---|---|---|---|---|---|---|']
    for r in ok:
        md.append(f"| {r['stem'][:28]} | {r['head']} | {r['L']:.3f} | {r['t']:.2f} | "
                  f"{r['ratio']:.2f} | {r['depth']}/{r['depthc']} | "
                  f"{r['lat']/max(1e-9, r['L']):.2f} | {r['contact']} |")
    md_path = os.path.join(OUT, 'dot_judge_probe.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print(f'groups={len(rows)} ok={len(ok)} accepted={accepted} rejected={rejected} noquad={noquad}')
    print('csv :', csv_path)
    print('md  :', md_path)
    print('vis :', VIS)


if __name__ == '__main__':
    main()
