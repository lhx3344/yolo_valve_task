# -*- coding: utf-8 -*-
"""Generate charts and frames for the defense PPT."""
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = r'D:/task_yolo/task4'
OUT = os.path.join(ROOT, 'ppt_assets_coffee')
os.makedirs(OUT, exist_ok=True)

# Chinese font
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
C_INK = '#4E3B30'
C_CREAM = '#F4EEDC'
C_MUTED = '#A19574'
C_GRID = '#D8C8B0'
C_BLUE = '#B54C2D'
C_ORANGE = '#CC830E'
C_GREEN = '#99570C'
C_GRAY = C_INK
plt.rcParams.update({
    'figure.facecolor': C_CREAM, 'axes.facecolor': C_CREAM,
    'text.color': C_INK, 'axes.labelcolor': C_INK,
    'xtick.color': C_INK, 'ytick.color': C_INK,
    'axes.edgecolor': C_INK, 'grid.color': C_GRID,
    'legend.facecolor': C_CREAM, 'legend.edgecolor': C_GRID,
    'savefig.facecolor': C_CREAM,
})


def read_csv(path):
    return list(csv.DictReader(open(path, encoding='utf-8-sig')))


def bar_metrics():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ['检测\nYOLO11n', '旋转框\nYOLO11n-OBB']
    m50 = [0.8119, 0.8564]
    m5095 = [0.4474, 0.6421]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, m50, width=0.36, color=C_BLUE, label='mAP@0.5')
    ax.bar(x + 0.18, m5095, width=0.36, color=C_ORANGE, label='mAP@0.5:0.95')
    for i, v in enumerate(m50):
        ax.text(i - 0.18, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
    for i, v in enumerate(m5095):
        ax.text(i + 0.18, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0); ax.set_ylabel('mAP')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title('独立测试族检测指标', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'metrics.png'), dpi=200); plt.close(fig)


def bar_adapt():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    groups = ['OBB', '检测']
    base = [0.656, 0.471]
    fit = [0.757, 0.580]
    x = np.arange(len(groups)); w = 0.32
    ax.bar(x - w / 2, base, w, color='#D9C7A8', label='基线')
    ax.bar(x + w / 2, fit, w, color=C_ORANGE, label='微调 last')
    for i, v in enumerate(base):
        ax.text(i - w / 2, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
    for i, v in enumerate(fit):
        ax.text(i + w / 2, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylim(0, 0.9); ax.set_ylabel('mAP@0.5:0.95')
    ax.grid(axis='y', alpha=0.25); ax.legend(fontsize=8)
    ax.set_title('同相机 25–32 帧微调前后（mAP50-95）', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'adapt.png'), dpi=200); plt.close(fig)


def bar_pck():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ['pose\n跨相机', 'crop\n跨相机', 'pose\n同相机', 'crop\n同相机']
    p05 = [0.330, 0.769, 0.712, 0.876]
    p10 = [0.735, 0.911, 0.905, 0.957]
    x = np.arange(4); w = 0.36
    ax.bar(x - w / 2, p05, w, color=C_BLUE, label='PCK@0.05')
    ax.bar(x + w / 2, p10, w, color=C_GREEN, label='PCK@0.1')
    for i, v in enumerate(p05):
        ax.text(i - w / 2, v + 0.02, f'{v:.2f}', ha='center', fontsize=7)
    for i, v in enumerate(p10):
        ax.text(i + w / 2, v + 0.02, f'{v:.2f}', ha='center', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel('PCK')
    ax.grid(axis='y', alpha=0.25); ax.legend(fontsize=8)
    ax.set_title('关键点精度：全图 pose vs 头部裁剪回归', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'pck.png'), dpi=200); plt.close(fig)


def curves():
    det = read_csv(os.path.join(ROOT, 'runs/detect_1280/results.csv'))
    obb = read_csv(os.path.join(ROOT, 'runs/obb_1280/results.csv'))
    pose = read_csv(os.path.join(ROOT, 'runs/pose_1280/results.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    ax.plot([int(r['epoch']) for r in det], [float(r['metrics/mAP50-95(B)']) for r in det],
            color=C_BLUE, label='检测 mAP50-95')
    ax.plot([int(r['epoch']) for r in det], [float(r['metrics/mAP50(B)']) for r in det],
            color=C_BLUE, linestyle='--', alpha=.6, label='检测 mAP50')
    ax.plot([int(r['epoch']) for r in obb], [float(r['metrics/mAP50-95(B)']) for r in obb],
            color=C_ORANGE, label='OBB mAP50-95')
    ax.plot([int(r['epoch']) for r in obb], [float(r['metrics/mAP50(B)']) for r in obb],
            color=C_ORANGE, linestyle='--', alpha=.6, label='OBB mAP50')
    ax.set_xlabel('epoch'); ax.set_ylabel('mAP'); ax.set_ylim(0, 1)
    ax.grid(alpha=.25); ax.legend(fontsize=7)
    ax.set_title('检测/OBB 训练曲线', fontsize=10)
    ax = axes[1]
    ax.plot([int(r['epoch']) for r in pose], [float(r['metrics/mAP50(P)']) for r in pose],
            color=C_GREEN, label='pose mAP50')
    ax.plot([int(r['epoch']) for r in pose], [float(r['metrics/mAP50-95(P)']) for r in pose],
            color=C_GREEN, linestyle='--', alpha=.7, label='pose mAP50-95')
    ax.set_xlabel('epoch'); ax.set_ylabel('mAP'); ax.set_ylim(0, 1)
    ax.grid(alpha=.25); ax.legend(fontsize=7)
    ax.set_title('YOLO11n-pose 训练曲线', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'curves.png'), dpi=200); plt.close(fig)


def flow():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis('off')
    boxes = [
        (0.02, '感知层', ['YOLO11n: hand / nut / wrench',
                          'YOLO11n-OBB: wrench_head / valve_dot',
                          '裁剪关键点: tip1 / tip2 / center'], C_BLUE),
        (0.35, '时序层', ['法兰四点编号 + 相似变换',
                          'KF 跟踪 / 手部遮挡桥接',
                          'observed-frame gate + 去抖分段'], C_GREEN),
        (0.68, '决策层', ['孔位配对：对角 (1,3) / (2,4)',
                          '首次操作序列 / 顺序判定',
                          '带框视频 + JSON/CSV'], C_ORANGE),
    ]
    for x, title, lines, color in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.22), 0.28, 0.58, boxstyle='round,pad=0.015',
                                    fc='white', ec=color, lw=2))
        ax.text(x + 0.14, 0.71, title, ha='center', va='center', fontsize=13,
                color=color, fontweight='bold')
        for i, t in enumerate(lines):
            ax.text(x + 0.02, 0.58 - i * 0.13, '• ' + t, fontsize=9, va='center')
    for x in (0.305, 0.635):
        ax.add_patch(FancyArrowPatch((x, 0.51), (x + 0.045, 0.51), arrowstyle='-|>',
                                     mutation_scale=18, color=C_GRAY, lw=2))
    ax.text(0.5, 0.06, '输入视频  →  逐帧感知  →  时序平滑  →  序列/判定/可视化',
            ha='center', fontsize=11, color=C_GRAY)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'flow.png'), dpi=220); plt.close(fig)


def diagonal():
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    pts = {1: (0, 1), 2: (1, 1), 3: (1, 0), 4: (0, 0)}
    colors = {1: '#B54C2D', 2: '#99570C', 3: '#CC830E', 4: '#A19574'}
    for k, (x, y) in pts.items():
        ax.scatter([x], [y], s=900, color=colors[k], zorder=3)
        ax.text(x, y, str(k), ha='center', va='center', color='white',
                fontsize=16, fontweight='bold', zorder=4)
    ax.annotate('', xy=pts[3], xytext=pts[1],
                arrowprops=dict(arrowstyle='<->', color='#CC830E', lw=3))
    ax.annotate('', xy=pts[4], xytext=pts[2],
                arrowprops=dict(arrowstyle='<->', color='#B54C2D', lw=3))
    ax.text(0.5, -0.22, '对角对：(1,3) 与 (2,4)', ha='center', fontsize=11)
    ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.35, 1.3); ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'diagonal.png'), dpi=220, transparent=True)
    plt.close(fig)


def grab_frame(video, idx, out, scale=1.0):
    cap = cv2.VideoCapture(video)
    i = 0
    frame = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i == idx:
            frame = fr
            break
        i += 1
    cap.release()
    if frame is not None:
        if scale != 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imencode('.jpg', frame)[1].tofile(out)
        print('frame', out)


def main():
    bar_metrics(); bar_adapt(); bar_pck(); curves(); flow(); diagonal()
    grab_frame(os.path.join(ROOT, 'outputs/model_cks_part1.mp4'), 10,
               os.path.join(OUT, 'frame_detect.jpg'))
    grab_frame(os.path.join(ROOT, 'outputs/model_final_correct.mp4'), 10,
               os.path.join(OUT, 'frame_correct.jpg'))
    grab_frame(os.path.join(ROOT, 'outputs/model_final_wrong.mp4'), 10,
               os.path.join(OUT, 'frame_wrong.jpg'))
    # keypoint example (already annotated with three points)
    src = os.path.join(ROOT, 'outputs/crop_26306_points_v2.jpg')
    if os.path.exists(src):
        img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
        cv2.imencode('.jpg', img)[1].tofile(os.path.join(OUT, 'keypoints.jpg'))
    # OBB/detection example
    src = os.path.join(ROOT, 'outputs/check_oracle_20.jpg')
    if os.path.exists(src):
        img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (960, 540))
        cv2.imencode('.jpg', img)[1].tofile(os.path.join(OUT, 'data_example.jpg'))
    print('assets in', OUT)


if __name__ == '__main__':
    main()
