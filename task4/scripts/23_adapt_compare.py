# -*- coding: utf-8 -*-
"""Before/after comparison for target-camera few-shot adaptation.

Protocol:
  target train : clipA (25 OBB / 32 detect frames)
  held-out test: clipB (131 OBB / 152 detect frames), never used for training or selection
  fine-tune    : from zero-shot n weights, freeze=10, lr0=5e-4, 30 epochs

Reads:
  outputs/adapt_eval_{baseline,adapted}_{obb,detect}_*.json
  outputs/model_adapt_{base,ft}_{part1,clipB}.{json,csv}
Writes:
  results/adapt_comparison.md
  results/adapt_comparison.png
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import oracle
from event_logic import TemporalConfig
from pipeline import Pipeline
from eval_utils import align_to_gt

ROOT = r'D:/task_yolo/task4'


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_labels(path):
    out = []
    with open(path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            v = row.get('label0', '')
            out.append(None if v == '' else int(v))
    return out


def gt_for(video):
    res = Pipeline(TemporalConfig()).analyze(obs for _, obs, _ in oracle.iter_video(video))
    return [s['label'] for s in res['states']], res['sequence']


def pipeline_metrics(video, jpath, cpath, gt_labels, gt_seq):
    d = load_json(jpath)
    if not d or not os.path.exists(cpath):
        return None
    pred_labels = load_labels(cpath)
    n = min(len(gt_labels), len(pred_labels))
    gt = gt_labels[:n]
    pr = pred_labels[:n]
    both = [(g, p) for g, p in zip(gt, pr) if g is not None and p is not None]
    agree = sum(1 for g, p in both if g == p)
    gt_n = sum(1 for g in gt if g is not None)
    pred_n = sum(1 for p in pr if p is not None)
    perm, mapped, exact = align_to_gt(d.get('sequence', []), gt_seq)
    occ = d.get('occlusion_stats', {})
    return dict(
        sequence=[x + 1 for x in d.get('sequence', [])],
        gt_sequence=[x + 1 for x in gt_seq],
        verdict_ok=bool(d.get('verdict', {}).get('ok')),
        verdict_reason=d.get('verdict', {}).get('reason', ''),
        exact=exact,
        agree=agree, compared=len(both),
        agreement=round(agree / max(1, len(both)), 4),
        coverage=round(min(1.0, pred_n / max(1, gt_n)), 4),
        pred_rate=round(pred_n / max(1, n), 4),
        gt_rate=round(gt_n / max(1, n), 4),
        gt_labeled=gt_n, pred_labeled=pred_n,
        runs=len(d.get('runs', [])),
        full_ops=len(d.get('full_sequence', [])),
        no_head=occ.get('no_head_detection_frames'),
        dots_lt4=occ.get('dots_below4_frames'),
        kf_frames=occ.get('engaged_kf_frames'),
        frames=occ.get('frames'),
    )


def metric(m):
    if not m:
        return None
    return dict(P=m.get('metrics/precision(B)', 0.0), R=m.get('metrics/recall(B)', 0.0),
                m50=m.get('metrics/mAP50(B)', 0.0), m5095=m.get('metrics/mAP50-95(B)', 0.0),
                per_class=m.get('per_class', {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'results'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    gt_part1 = gt_for('test_720_clipB_part1')
    gt_clipB = gt_for('test_720_clipB')

    det_base = metric(load_json(os.path.join(ROOT, 'outputs', 'adapt_eval_baseline_detect.json')))
    det_best = metric(load_json(os.path.join(ROOT, 'outputs', 'adapt_eval_adapted_detect_best.json')))
    det_last = metric(load_json(os.path.join(ROOT, 'outputs', 'adapt_eval_adapted_detect_last.json')))
    obb_base = metric(load_json(os.path.join(ROOT, 'outputs', 'adapt_eval_baseline_obb.json')))
    obb_best = metric(load_json(os.path.join(ROOT, 'outputs', 'adapt_eval_adapted_obb_best.json')))
    obb_last = metric(load_json(os.path.join(ROOT, 'outputs', 'adapt_eval_adapted_obb_last.json')))

    rows = []
    for task, b, f, l in (('OBB', obb_base, obb_best, obb_last),
                          ('detect', det_base, det_best, det_last)):
        if b:
            rows.append((task + ' baseline', b))
        if f:
            rows.append((task + ' fine-tuned (best)', f))
        if l:
            rows.append((task + ' fine-tuned (last)', l))

    md = ['# 目标相机 20–50 帧同域微调：前后对比\n',
          '协议：clipA（目标相机 25 帧 OBB / 32 帧 detect）微调，clipB（131/152 帧）完全留出测试；'
          '从零样本 n 权重初始化，freeze=10，lr0=5e-4，30 epoch。\n',
          '## 1. 检测指标（clipB 留出集）\n',
          '| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 |', '|---|---|---|---|---|']
    for name, m in rows:
        md.append(f"| {name} | {m['P']:.3f} | {m['R']:.3f} | {m['m50']:.3f} | {m['m5095']:.3f} |")

    md += ['\n### 分类别 AP@0.5 / AP@0.5:0.95\n',
           '| 类别 | 基线 AP50 | 微调(last) AP50 | Δ | 基线 AP50-95 | 微调(last) AP50-95 | Δ |',
           '|---|---|---|---|---|---|---|']
    for task, b, f in (('OBB', obb_base, obb_last or obb_best),
                       ('detect', det_base, det_last or det_best)):
        if not b or not f:
            continue
        classes = sorted(set(b.get('per_class', {})) | set(f.get('per_class', {})))
        for c in classes:
            bc = b.get('per_class', {}).get(c, {})
            fc = f.get('per_class', {}).get(c, {})
            if not bc or not fc:
                continue
            md.append(f"| {task}/{c} | {bc.get('AP50', 0):.3f} | {fc.get('AP50', 0):.3f} | "
                      f"{fc.get('AP50', 0) - bc.get('AP50', 0):+.3f} | "
                      f"{bc.get('AP50_95', 0):.3f} | {fc.get('AP50_95', 0):.3f} | "
                      f"{fc.get('AP50_95', 0) - bc.get('AP50_95', 0):+.3f} |")

    md += ['\n## 2. 端到端序列（同留出片段）\n',
           '| 视频 | 配置 | 序列 | 判定 | 序列一致 | 帧一致率 | 标记率(模型/GT) | 无头部帧 | 点<4 帧 | KF 咬合帧 |',
           '|---|---|---|---|---|---|---|---|---|---|']
    pipe_rows = []
    for video, (gt_labels, gt_seq) in (('part1', gt_part1), ('clipB', gt_clipB)):
        for tag, jname, cname, label in (
                ('base', f'model_adapt_base_{video}.json', f'model_adapt_base_{video}.csv', 'baseline'),
                ('ft', f'model_adapt_ft_{video}.json', f'model_adapt_ft_{video}.csv', 'fine-tuned')):
            m = pipeline_metrics(video, os.path.join(ROOT, 'outputs', jname),
                                 os.path.join(ROOT, 'outputs', cname), gt_labels, gt_seq)
            if not m:
                continue
            pipe_rows.append((video, label, m))
            md.append(f"| {video} | {label} | {m['sequence']} | "
                      f"{'OK' if m['verdict_ok'] else 'WRONG'} | {m['exact']} | "
                      f"{m['agreement']:.3f} | {m['pred_rate']:.2f}/{m['gt_rate']:.2f} | {m['no_head']} | "
                      f"{m['dots_lt4']} | {m['kf_frames']} |")

    md += ['\n说明：帧一致率只在 GT 与预测都有标签的帧上统计；标记率 = 有标签帧 / 总帧（模型/GT），'
           '避免“少预测换取高一致率”的假象。GT 序列：' +
           f"part1={[x+1 for x in gt_part1[1]]}, clipB={[x+1 for x in gt_clipB[1]]}。\n"]

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    names, m50, m5095 = [], [], []
    for name, m in rows:
        if 'best' in name:
            continue  # figure uses the fixed-schedule (last) fine-tuned model
        names.append(name)
        m50.append(m['m50']); m5095.append(m['m5095'])
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], m50, width=0.4, label='mAP@0.5')
    ax.bar([i + 0.2 for i in x], m5095, width=0.4, label='mAP@0.5:0.95')
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
    ax.set_ylim(0, 1); ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=8)
    ax.set_title('detection on clipB')

    ax = axes[1]
    labels = [f'{v}\n{l}' for v, l, _ in pipe_rows]
    agr = [m['agreement'] for _, _, m in pipe_rows]
    cov = [m['pred_rate'] for _, _, m in pipe_rows]
    x = range(len(pipe_rows))
    ax.bar([i - 0.2 for i in x], agr, width=0.4, label='frame agreement')
    ax.bar([i + 0.2 for i in x], cov, width=0.4, label='model label rate')
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05); ax.grid(axis='y', alpha=0.3); ax.legend(fontsize=8)
    ax.set_title('end-to-end tracking quality')

    ax = axes[2]
    if pipe_rows:
        nh = [m['no_head'] for _, _, m in pipe_rows]
        ax.bar(list(range(len(nh))), nh, color='#d95f5f')
        ax.set_xticks(list(range(len(nh)))); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title('frames with no head detection'); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'adapt_comparison.png'), dpi=150)
    plt.close(fig)

    path = os.path.join(args.out_dir, 'adapt_comparison.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('wrote', path)


if __name__ == '__main__':
    main()
