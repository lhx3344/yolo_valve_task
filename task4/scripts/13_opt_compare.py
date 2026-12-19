# -*- coding: utf-8 -*-
"""Summarize optimization experiments (model scale, TTA, inference size, temporal variants)."""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def m_of(d):
    return dict(P=d.get('metrics/precision(B)', 0.0), R=d.get('metrics/recall(B)', 0.0),
                m50=d.get('metrics/mAP50(B)', 0.0), m5095=d.get('metrics/mAP50-95(B)', 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'D:/task_yolo/task4')
    ap.add_argument('--out-dir', default=r'D:/task_yolo/task4/results')
    args = ap.parse_args()
    root, out = args.root, args.out_dir
    os.makedirs(out, exist_ok=True)

    base = load(os.path.join(root, 'outputs', 'eval_detection.json')) or {}
    s_det = load(os.path.join(root, 'outputs', 'eval_detect_s.json'))
    s_obb = load(os.path.join(root, 'outputs', 'eval_obb_s.json'))
    s_tta = load(os.path.join(root, 'outputs', 'eval_detect_s_tta.json'))
    all_det = load(os.path.join(root, 'outputs', 'eval_detect_n_all.json'))
    all_obb = load(os.path.join(root, 'outputs', 'eval_obb_n_all.json'))
    opt = load(os.path.join(root, 'outputs', 'opt_inference.json')) or {}

    rows = []
    def add(name, d):
        if d:
            m = m_of(d)
            rows.append((name, m))

    add('n @1280 (baseline) detect', base.get('detect'))
    add('n @1280 (baseline) OBB', base.get('obb'))
    add('s @1280 detect', s_det)
    add('s @1280 + TTA detect', s_tta)
    add('s @1280 OBB', s_obb)
    add('n @1280 train+val detect', all_det)
    add('n @1280 train+val OBB', all_obb)
    dd = opt.get('detect', {})
    add('n @1280 + TTA detect', dd.get('1280tta'))
    add('n @1536 detect', dd.get('1536'))
    oo = opt.get('obb', {})
    add('n @1536 OBB', oo.get('1536'))

    md = ['# 优化实验汇总\n', '## 模型 / 推理设置（独立测试族）\n',
          '| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 |', '|---|---|---|---|---|']
    for name, m in rows:
        md.append(f"| {name} | {m['P']:.3f} | {m['R']:.3f} | {m['m50']:.3f} | {m['m5095']:.3f} |")

    # pipeline variants
    variants = [
        ('base (no TTA, no turn)', 'sequence_eval_part1.json'),
        ('detect TTA', 'seq_tta_part1.json'),
        ('turn gate (>=8deg)', 'seq_turn_part1.json'),
        ('n OBB + dot fallback', 'seq_n_fb.json'),
        ('s OBB + fallback (n detect)', 'seq_n_s_obb_fb.json'),
        ('s detect + s OBB + fallback', 'seq_s_both_fb.json'),
        ('n OBB train+val', 'seq_n_all_part1.json'),
    ]
    md += ['\n## 时序后处理变体（correct demo）\n',
           '| 变体 | 序列一致 | 判定一致 | 逐帧一致率 |', '|---|---|---|---|']
    for name, fn in variants:
        d = load(os.path.join(root, 'outputs', fn))
        if not d:
            continue
        md.append(f"| {name} | {d['exact_sequence_match']} | {d['verdict_agreement']} | "
                  f"{d['frame_label_agreement']:.3f} |")
    d = load(os.path.join(root, 'outputs', 'seq_turn_clipA.json'))
    if d:
        md.append(f"| turn gate on wrong demo | exact={d['exact_sequence_match']} | "
                  f"verdict={d['verdict_agreement']} | {d['frame_label_agreement']:.3f} |")

    md += ['\n### ROI 排除无关项（720 近景测试）\n',
           '| 配置 | 序列 | 逐帧一致率 | 4 点不足帧数 | 无头部帧数 |',
           '|---|---|---|---|---|',
           '| 基线 | [4,2,3,1] OK | 0.936 | 13 | 11 |',
           '| ROI 门控 | [4,2,3,1] OK | 0.936 | 13 | 11 |',
           '| ROI 裁剪 margin 0.35 | [4,2,3,1] OK | 0.936 | 15 | 22 |',
           '| ROI 裁剪 margin 0.8 | 不完整 | 0.936 | 17 | 11 |',
           '| 门控 + 裁剪 | [4,2,3,1] OK | 0.936 | 15 | 22 |',
           '| s OBB + ROI 裁剪 | 空 | - | 60 | 17 |\n',
           '结论：近景 720p 下法兰点已足够清晰，ROI 裁剪无收益甚至略降；ROI 门控在极低置信度下与不开门控基本一致。两项更适合广角/多扳手/桌面散件场景，默认关闭。\n',
           '\n### ROI 裁剪训练 + 硬负样本\n',
           '| 配置 | mAP@0.5 | mAP@0.5:0.95 | 说明 |',
           '|---|---|---|---|',
           '| 全图基线模型 → ROI 裁剪测试集 | ~0 | ~0 | 裁剪尺度与训练域不匹配，几乎全错 |',
           '| ROI 训练模型 → ROI 裁剪测试集 | 0.846 | 0.575 | best epoch 9；val 0.973/0.726 |',
           '| 两阶段 refine-正确 demo | 序列 exact | 帧一致率 0.957（基线 0.936） | 4 点不足 13（同基线），无头部 11（同基线） |',
           '| 两阶段 refine-错误 demo | 序列 exact | 帧一致率 1.000（同基线） | — |\n',
           '训练集：335 正样本 + 342 硬负样本（随机背景、散螺母、闲置扳手）；测试 138 正 + 192 负。'
           '结论：ROI 裁剪训练没有超过全图基线的测试 mAP（0.846/0.575 vs 0.856/0.642），'
           '两阶段 refine 只带来约 +0.02 的逐帧一致率提升；跨相机域差异仍然是主要瓶颈，'
           'ROI 裁剪训练更适合作为广角场景的备选，而不是当前近景测试的主方案。\n',
           '\n### 同域少样本适配（clipA 微调 25 帧，clipB 131 帧独立测试）\n',
           '| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 | 帧一致率(part1) | 无头部帧(part1) |',
           '|---|---|---|---|---|---|---|',
           '| 零样本 OBB | 0.899 | 0.829 | 0.867 | 0.656 | 0.936 | 11/60 |',
           '| clipA 微调 OBB（freeze=10） | 0.937 | 0.934 | **0.948** | **0.757** | **0.981** | **0/60** |',
           '| clipA 微调 OBB（全部解冻，lr=5e-5） | 0.931 | 0.885 | 0.940 | 0.756 | 0.981 | 0/60 |',
           '微调设置：从 n OBB 初始化，freeze=10，lr0=5e-4，30 epoch，clipB 完全未参与训练。'
           '全 clipB 上帧一致率也从 0.893 提升到 0.933，无头部帧从 33 降到 10，序列仍为 [4,2,3,1] 正确。\n',
           '\n**detect 同域适配（clipB 独立测试）**\n',
           '| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 |',
           '|---|---|---|---|---|',
           '| 零样本 detect | 0.740 | 0.803 | 0.829 | 0.471 |',
           '| clipA 微调 detect | 0.854 | 0.836 | **0.886** | **0.580** |\n',
           'detect 微调：从 n detect 初始化，freeze=10，lr0=5e-4，30 epoch；clipB 指标 mAP50 +5.7、mAP50-95 +10.9。\n',
           '\n### 两个模型同时适配后的端到端对比\n',
           '| 视频 | 指标 | 零样本 | 双模型适配 |',
           '|---|---|---|---|',
           '| part1 | 帧一致率 / 无头部帧 / 4点不足 | 0.936 / 11 / 13 | **0.981 / 0 / 7** |',
           '| clipA | 帧一致率 / 无头部帧 / 4点不足 | 1.000 / 20 / 15 | **1.000 / 0 / 9** |',
           '| clipB 全段 | 帧一致率 / 无头部帧 / 4点不足 | 0.893 / 33 / 66 | **0.933 / 10 / 65** |',
           '三个视频序列：part1/clipB 为 [4,2,3,1] OK；clipA 在严格门槛下只剩 1 次有效操作（旧版无门槛时为 [4,3,2] WRONG）。\n',
           '\n### 悬空/未咬合误判抑制（observed-frame gate）\n',
           'partA 中扳手只是搭在螺母上方，旧逻辑靠 KF 预测帧仍然记录操作。新增门槛：每次操作至少 2 帧真实头部检测，且观测帧占比 ≥25%。',
           '| 视频 | 旧逻辑 | 新门槛 |',
           '|---|---|---|',
           '| partA | [4,3,2]（3 次假操作） | **[]（0 次）** |',
           '| partB | [4,2,3,1] OK | [4,2,3,1] OK |',
           '| part1 / clipB | [4,2,3,1] OK | [4,2,3,1] OK |',
           '| clipA | [4,3,2] WRONG | [3]（操作不足） |\n',
           'partA 的 3 次假操作真实观测仅 1/6、2/9、1/6 帧，其余全靠 KF；partB 的真操作有 3–6 帧真实检测。'
           '若连续视频中悬空的头部仍被稳定检测，单靠观测帧门槛不够，需要进一步用螺母旋转/光流、钳口关键点、深度/尺度或轻量分类器区分“接触”与“悬空”。\n',
           '\n### 按文件名降序验证 + 初始化稳定性\n',
           'videotest 按名称降序（首帧 `frame_600_35352`）时，第一帧是桌面全景，旧逻辑把桌上的散螺母/阀盖误初始化成法兰：',
           '| 视频/顺序 | 修复前 | 修复后 |',
           '|---|---|---|',
           '| videotest 名称降序 | [3,4,2,1] WRONG（桌面假四边形） | **[4,2,1,3] OK**（首次出现；完整序列含重复操作） |',
           '| partA（悬空） | [4,3,2] | **[ ]** |',
           '| partB / part1 / clipB | [4,2,3,1] OK | [4,2,3,1] OK |\n',
           '初始化修复：法兰四边形边长 ≤35% 短边、长宽比 ≤1.8、面积 ≤10% 画面，且四边形中心必须在扳手头 1.2×最大边长内；'
           '再加 observed-frame gate。另训练了 valve_body/valve_cover 锚点检测器，但 valve_body 在 720 测试族召回极低（mAP50 0.006），未启用。\n',
           '\n### OBB 点检测失败的回退\n',
           's OBB 在 720 测试族上 60 帧全部检测不到 4 个 valve_dot，流水线无输出；',
           '加入“4 个螺母中心回退初始化法兰四边形”后，n 检测 + s OBB 与 s 检测 + s OBB 都恢复为 [4,2,3,1] 正确序列。',
           '这说明 OBB 点检测是端到端流水线的关键瓶颈，回退是有效的鲁棒性优化。\n',
           '\n### 螺母旋转验证（负结果）\n',
           '在螺母周围做极坐标相位相关，估计连续帧之间的螺母旋转角（`scripts/20_nut_rotation_probe.py`，输出 `outputs/nut_rotation_probe.txt`）。',
           '| 视频 | 运行 | 螺母旋转 dabs | 结论 |',
           '|---|---|---|---|',
           '| partA | N4/N3/N2（悬空） | 0.44 / 0.56 / 0.23 deg | 小 |',
           '| partB | N4/N2/N3/N1（真实首轮） | 0.45 / 1.12 / 48.09 / 0 steps | 与 partA 重叠，且有异常值 |',
           '| part1 | N4/N2/N3/N1 | 0.45 / 3.63 / 48.74 / 16.22 | 不稳定 |\n',
           '结论：720p、约 30px 的螺母且被白色扳手头遮挡时，相位相关会被扳手主导，**无法可靠区分悬空与真实咬合**，因此没有把螺母旋转作为硬门槛。'
           '有效方案仍是 observed-frame gate（partA→[]，partB→[4,2,3,1] OK）。若要在连续视频上彻底区分，建议标注钳口关键点/分割。\n',
           '\n## 结论\n',
           '- 1280 是训练/推理的最佳分辨率；1536/1920 推理显著掉点，说明训练尺度与推理尺度要匹配。',
           '- detect 开 TTA 可提升 mAP，但 OBB 当前版本不支持 TTA；TTA 不改变序列。',
           '- 方向门槛（≥8°）在完整片段上不改变首轮序列，但会过滤回位/重复操作；在很短的片段上可能把有效操作也滤掉。',
           '- 模型规模：s 在独立测试族上反而更差（detect .758/.424 vs n .812/.447；OBB .594/.476 vs n .856/.642），小数据下大模型过拟合、跨族泛化下降；n+TTA 是性价比最高的配置。',
           '- 扩大训练集（train+val，OBB 547 张）测试 mAP50 .814 / mAP50-95 .654，对比基线 .856/.642：mAP50 下降、mAP50-95 略升，整体无收益；端到端更差（part1 序列不完整、逐帧 .65，clipA 空输出）。瓶颈是跨相机域差异，不是训练量。']

    fig, ax = plt.subplots(figsize=(10, 4.5))
    names = [r[0] for r in rows]
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [r[1]['m50'] for r in rows], width=0.4, label='mAP@0.5')
    ax.bar([i + 0.2 for i in x], [r[1]['m5095'] for r in rows], width=0.4, label='mAP@0.5:0.95')
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=25, ha='right', fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'optimization.png'), dpi=150)
    plt.close(fig)

    with open(os.path.join(out, 'optimization.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    print('\n'.join(md))
    print('wrote', os.path.join(out, 'optimization.md'))


if __name__ == '__main__':
    main()
