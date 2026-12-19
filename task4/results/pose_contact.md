# 钳口关键点与接触门控（2026-12-08）

用户完成了 `train/labels/dot_judge` 全部标注：711 个 JSON、1222 个完整头部实例，每头 3 点（tip1/tip2/center）。本报告记录关键点模型和接触门控的优化结果。

## 1. 数据与模型

- pose 数据集：train 370 图 / 523 实例；val 167 / 494；test（720p）152 / 205。
- tip1/tip2 的人工顺序不一致（约 787/435），转换时按“钳口内侧方向”自动统一，`flip_idx=[1,0,2]`。
- 基础模型：`yolo11n-pose`，1280，freeze=10，lr0=1e-3，51 epoch 早停（best 23）。
- 同相机适配：clipA 25 帧微调，30 epoch，freeze=10，lr0=5e-4（`runs/pose_adapt`）。

### 指标

| 模型 | 测试集 | Box mAP50 | Pose mAP50 | Pose mAP50-95 | PCK@0.05 | PCK@0.1 | 中位归一化误差 |
|---|---|---|---|---|---|---|---|
| pose_1280 best | 720p test | 0.819 | 0.834 | 0.816 | 0.330 | 0.735 | 0.068 |
| pose_adapt last | clipB | **0.940** | **0.956** | **0.951** | **0.712** | **0.905** | **0.034** |

分关键点（pose_adapt last, clipB）：

| 点 | PCK@0.05 | PCK@0.1 | 中位误差 |
|---|---|---|---|
| tip1 | 0.665 | 0.899 | 0.037 |
| tip2 | 0.584 | 0.868 | 0.041 |
| center | 0.888 | 0.949 | 0.019 |

结论：同相机 25 帧微调后，关键点精度显著提升；钳口中心最准，两个尖在 720p 下仍有约 4% 头部框对角线的中位误差。

## 2. 接触门控

新增：

- `src/contact.py`：钳口开口线、内部方向、孔位投影、开口宽度、中心距离、深度/横向偏差。
- `ModelBundle` 支持 `pose_weights`。
- `Pipeline` 支持 `contact_gate`、`contact_fallback`、阈值参数；接触通过时可用钳口轴线替代 OBB 长轴。
- `06_infer.py`：`--pose`、`--contact-gate`、`--no-contact-fallback`、`--contact-near-frac`、`--contact-lat-frac`、`--contact-min-kconf`。
- PyCharm 启动器：`--contact`（自动使用 pose_adapt last + contact gate）。

### 结果（fallback 模式，推荐）

| 视频 | 序列 | 判定 | 接触帧（接受/拒绝/缺失/回退） |
|---|---|---|---|
| part1 | [4,2,3,1] | OK | 26 / 24 / 6 / 24 |
| clipB | [4,2,3,1] | OK | 34 / 32 / 15 / 32 |
| synthetic wrong | [4,3,2,1] | WRONG | 15 / 9 / 3 / 9 |
| partB | [4,2,3,1] | OK | 31 / 27 / 12 / 27 |
| partA | [3,2] / [3]（strict） | 不完整 | 4 / 8 / 1 / 8 |

- fallback 模式下序列与无接触门控一致；part1 与 GT 序列完全一致、逐帧一致率约 0.981。
- 错误顺序视频仍判 WRONG。
- 接触统计写入 CSV/JSON，可用于逐帧分析。

### 严格模式（`--no-contact-fallback`）

默认阈值（near/lat=0.5，kconf=0.3）：

- part1 仍为 [4,2,3,1] OK；
- partB 丢失 N2，输出 [4,1,3] —— **误删真实操作**；
- partA 为 [3]。

放宽到 near/lat=0.7、kconf=0.2：

- part1 [4,2,3,1] OK；
- partB [4,2,3,1] OK；
- partA [3]（与基线相同）。

结论：**接触门控目前适合 fallback/建议性使用，不宜作为严格硬门槛**。当前深度上的钳口尖误差、以及“悬空直接悬在螺母上方”的困难样本不足，使接触分数在真实操作和悬停之间仍有重叠。

## 3. 文件

- pose 数据：`data/pose/`，适配数据：`data/pose_clipA`、`data/pose_clipB`、`data/pose_adapt.yaml`
- 权重：`runs/pose_1280/weights/best.pt`、`runs/pose_adapt/weights/last.pt`
- 指标：`outputs/pose_pck.json`、`outputs/pose_pck_adapt_best.json`、`outputs/pose_pck_adapt_last.json`
- 门控视频：`outputs/model_cg_part1.mp4`、`model_cg_clipB.mp4`、`model_cg_partB.mp4`、`model_cg_partA.mp4`、`model_cg_wrong.mp4`
- 脚本：`29_build_pose_dataset.py`、`30_eval_pose_pck.py`、`31_build_pose_adapt.py`、`src/contact.py`

## 4. 复现命令

```bash
python -I scripts/29_build_pose_dataset.py
python -I scripts/03_train.py --task pose --imgsz 1280 --epochs 100 --batch 4 --lr0 1e-3 --freeze 10 --name pose_1280
python -I scripts/30_eval_pose_pck.py
python -I scripts/31_build_pose_adapt.py
python -I scripts/03_train.py --task pose --model runs/pose_1280/weights/best.pt --data data/pose_adapt.yaml \
  --epochs 30 --batch 4 --lr0 5e-4 --freeze 10 --name pose_adapt
python -I scripts/30_eval_pose_pck.py --weights runs/pose_adapt/weights/last.pt --data data/pose_adapt.yaml \
  --split test --out outputs/pose_pck_adapt_last.json
python -I scripts/06_infer.py --video data/videos/test_720_clipB_part1.mp4 \
  --detect runs/detect_adapt_cmp/weights/last.pt --obb runs/obb_adapt_cmp/weights/last.pt \
  --pose runs/pose_adapt/weights/last.pt --contact-gate
```

PyCharm：`run_in_pycharm.py --contact`（或 Run Configuration 里加 `--contact`）。

## 5. 下一步

1. **裁剪关键点回归器**：在头部 OBB 裁剪（192×192）上回归 3 点，预计把尖的误差从 ~4% 降到 ~1–2%，接触分数才可能真正分开悬空/咬合。
2. **当前保留 observed-frame gate + 几何接触门控**（strict/fallback 可选），不继续该拓展方向。
3. 如果后续获得更多跨相机困难视频，再评估其他规则改进。
