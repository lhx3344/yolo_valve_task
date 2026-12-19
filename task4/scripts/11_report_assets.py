# -*- coding: utf-8 -*-
"""Collect experiment outputs into report-ready tables and figures."""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def detection_table(eval_json):
    lines = ['| model | P | R | mAP@0.5 | mAP@0.5:0.95 |', '|---|---|---|---|---|']
    if not eval_json:
        return '*(eval_detection.json missing)*\n'
    for task in ('detect', 'obb'):
        r = eval_json.get(task)
        if not r:
            continue
        k = lambda a: r.get(f'metrics/{a}(B)', r.get(f'metrics/{a}', 0.0))
        lines.append(f"| {task} | {k('precision'):.3f} | {k('recall'):.3f} | "
                     f"{k('mAP50'):.3f} | {k('mAP50-95'):.3f} |")
    return '\n'.join(lines) + '\n'


def seq_table(items):
    lines = ['| video | GT sequence | pred sequence | verdict | exact | frame agree |',
             '|---|---|---|---|---|---|']
    for name, path in items:
        d = load_json(path)
        if not d:
            lines.append(f'| {name} | - | - | - | - | - |')
            continue
        lines.append(
            f"| {name} | {[x+1 for x in d['gt_first_sequence']]} | "
            f"{[x+1 for x in d['pred_aligned_first']]} | "
            f"{'OK' if d['pred_verdict'].get('ok') else 'WRONG'} | "
            f"{d['exact_sequence_match']} | {d['frame_label_agreement']:.3f} |")
    return '\n'.join(lines) + '\n'


def compare_figure(path, out_png):
    if not os.path.exists(path):
        return False
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    if not rows:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    groups = [('smooth', 'smooth window'), ('min_frames', 'min dwell frames'),
              ('conf', 'det conf')]
    for ax, (exp, label) in zip(axes, groups):
        sub = [r for r in rows if r['experiment'] == exp]
        if not sub:
            continue
        x = [float(r['smooth'] if exp == 'smooth' else
                   r['min_frames'] if exp == 'min_frames' else r['det_conf']) for r in sub]
        exact = [1.0 if r['exact_vs_gt'] == 'True' else 0.0 for r in sub]
        agree = [float(r['frame_agree']) for r in sub]
        runs = [int(r['n_runs']) for r in sub]
        ax.plot(x, exact, 'o-', label='exact sequence')
        ax.plot(x, agree, 's-', label='frame agreement')
        ax.plot(x, [min(r, 12) / 12 for r in runs], '^-', label='runs / 12')
        ax.set_xlabel(label)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'D:/task_yolo/task4')
    ap.add_argument('--out-dir', default=r'D:/task_yolo/task4/results')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    root = args.root

    det = load_json(os.path.join(root, 'outputs', 'eval_detection.json'))
    seq_items = [
        ('correct (part1)', os.path.join(root, 'outputs', 'sequence_eval_part1.json')),
        ('wrong (clipA)', os.path.join(root, 'outputs', 'sequence_eval_clipA.json')),
    ]
    compare_csv = os.path.join(root, 'outputs', 'compare.csv')
    compare_png = os.path.join(args.out_dir, 'compare.png')

    md = ['# 任务四实验结果汇总\n', '## 检测指标（独立测试族）\n',
          detection_table(det), '\n## 视频序列判定\n', seq_table(seq_items)]
    quad_lines = ['\n## 法兰四点固定距离（诊断）\n',
                  '| run | frames | side(px) | diag(px) | diag/side | std |',
                  '|---|---|---|---|---|---|']
    for name, path in [
        ('oracle correct', os.path.join(root, 'outputs', 'oracle_test_720_clipB_part1.json')),
        ('oracle wrong', os.path.join(root, 'outputs', 'oracle_test_720_clipA.json')),
        ('model correct', os.path.join(root, 'outputs', 'model_test_720_clipB_part1.json')),
        ('model wrong', os.path.join(root, 'outputs', 'model_test_720_clipA.json')),
    ]:
        d = load_json(path)
        if not d:
            continue
        q = d.get('quad_stats') or {}
        quad_lines.append(f"| {name} | {q.get('frames', 0)} | {q.get('side_mean_px', '-')} | "
                          f"{q.get('diag_mean_px', '-')} | {q.get('diag_side_ratio_mean', '-')} | "
                          f"{q.get('diag_side_ratio_std', '-')} |")
    md += quad_lines

    if compare_figure(compare_csv, compare_png):
        md += ['\n## 对比实验\n', f'![compare]({os.path.basename(compare_png)})\n',
               f'原始数据：`{compare_csv}`\n']
    summary = os.path.join(args.out_dir, 'summary.md')
    with open(summary, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('wrote', summary)
    if os.path.exists(compare_png):
        print('wrote', compare_png)


if __name__ == '__main__':
    main()
