# 头部裁剪关键点回归器 vs YOLO-pose（2026-12-08）

## 1. 优化内容

- 在头部 OBB 外扩 25% 的 192×192 裁剪上训练 ResNet18，直接回归 3 个钳口点。
- 数据：`data/pose` 的 train/val/test；同相机适配使用 `data/pose/train + pose_clipA`，clipB 留出。
- 增强：旋转 ±12°、缩放 0.9–1.1、平移 ±8px、水平翻转（交换 tip1/tip2）、亮度/对比度。
- 损失：SmoothL1，两个尖权重 2×，中心 1×。
- 权重：`runs/crop_kpt/weights/last.pt`（跨相机）、`runs/crop_kpt_adapt/weights/last.pt`（clipA 微调）。

## 2. 关键点精度对比（PCK）

| 模型 | 测试集 | PCK@0.05 | PCK@0.1 | 中位误差 | tip1@0.1 | tip2@0.1 | center@0.1 |
|---|---|---|---|---|---|---|---|
| pose_1280（全图 YOLO-pose） | 720 test | 0.330 | 0.735 | 0.068 | 0.658 | 0.674 | 0.874 |
| **crop_kpt last（裁剪回归）** | 720 test | **0.769** | **0.911** | **0.026** | 0.888 | 0.893 | 0.951 |
| pose_adapt last | clipB | 0.712 | 0.905 | 0.034 | 0.899 | 0.868 | 0.949 |
| **crop_kpt_adapt last** | clipB | **0.876** | **0.957** | **0.021** | 0.944 | 0.944 | 0.983 |

结论：裁剪回归把两个尖的精度从 ~0.66–0.67（@0.1）提升到 **0.89**（跨相机）/ **0.94**（同相机），中位误差降到 ~2–2.6% 框对角线。

注：裁剪回归用标注/检测头框做裁剪；部署时用 OBB 检测框（clipB mAP50 0.94）。pose 模型使用自己的预测框。两者不完全等价，但裁剪模型的精度优势很大。

## 3. 接触门控前后对比

统一使用同相机适配的 detect/OBB（`runs/detect_adapt_cmp`、`runs/obb_adapt_cmp` last）。

| 配置 | part1 | clipB | partB | 错误视频 | partA |
|---|---|---|---|---|---|
| 无接触门控 | [4,2,3,1] OK | [4,2,3,1] OK | [4,2,3,1] OK | [4,3,2,1] WRONG | [3] |
| pose fallback | [4,2,3,1] OK | [4,2,3,1] OK | [4,2,3,1] OK | WRONG | [3,2] |
| pose strict 默认阈值 | OK | — | **[4,1,3] 误删 N2** | — | [3] |
| pose strict 放宽 | OK | — | OK | — | [3] |
| crop fallback | OK | OK | OK | WRONG | [3,2] |
| **crop strict 默认阈值** | **[4,2,3,1] OK** | **[4,2,3,1] OK** | **[4,2,3,1] OK** | **WRONG** | **[3]** |

crop strict 默认阈值（near/lat=0.5，kconf 不卡）接触统计：

| 视频 | 接受 / 拒绝 / 缺失 | 序列 |
|---|---|---|
| part1 | 21 / 31 / 4 | [4,2,3,1] OK |
| clipB | 25 / 43 / 13 | [4,2,3,1] OK |
| partB | 21 / 38 / 11 | [4,2,3,1] OK |
| wrong | 16 / 9 / 2 | [4,3,2,1] WRONG |
| partA | 2 / 10 / 1 | [3] |

结论：**裁剪关键点让严格接触门控变得可用**——part1/clipB/partB 的真实操作全部保留，错误顺序仍判错，partA 与基线一致（没有额外增加操作）。pose 模型在同样严格阈值下会误删 partB 的 N2。

## 4. 使用方式

```bash
# 推荐：裁剪关键点 + 严格接触门控
python -I scripts/06_infer.py --video "D:/.../test.mp4" \
  --detect runs/detect_adapt_cmp/weights/last.pt \
  --obb runs/obb_adapt_cmp/weights/last.pt \
  --crop-kpt runs/crop_kpt_adapt/weights/last.pt \
  --contact-gate --no-contact-fallback
```

PyCharm：

```text
run_in_pycharm.py --adapted --contact-strict
```

- `--contact`：crop 接触门控 + fallback（更保守）；
- `--contact-strict`：crop 接触门控 + 严格模式（当前测试片段上效果最好）；
- 如果目标相机没有 clipA 类似数据，用 `runs/crop_kpt/weights/last.pt`（跨相机）替代。

## 5. 文件

- 模型：`runs/crop_kpt/weights/last.pt`（跨相机）、`runs/crop_kpt_adapt/weights/last.pt`（同相机）
- PCK：`outputs/crop_kpt_pck_last.json`、`outputs/crop_kpt_adapt_pck_last.json`
- 视频：`outputs/model_cks_part1.mp4`、`model_cks_clipB.mp4`、`model_cks_partB.mp4`、`model_cks_partA.mp4`、`model_cks_wrong.mp4`
- 代码：`src/crop_kpt.py`、`scripts/33_train_crop_kpt.py`、`scripts/34_eval_crop_kpt.py`

## 6. 局限与下一步

- 裁剪回归依赖头部框；OBB 漏检时无法出点（可用 pose/回退）。
- partA 仍为 [3]：该片段本身可能包含一次真实短操作，接触门控没有额外增加假操作；如果它应完全为空，仍需要专门的“悬空”困难负样本。
- 接触判据目前是硬几何规则；本轮不做进一步学习型拓展，保留几何门控 + strict/fallback。
