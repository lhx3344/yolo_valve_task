# 构造的错误顺序视频（用于验证顺序判定）

## 1. 构造方法

原始正确视频：`test_720_clipB_part1`（前 60 帧中含两轮操作，取第一轮 30 帧）。

按标注真值分割出四次操作：

| 操作 | 帧范围 |
|---|---|
| N4 | 0–8 |
| N2 | 9–17 |
| N3 | 18–24 |
| N1 | 25–29 |

- **正确对照**：保持原顺序 `[4,2,3,1]`；
- **错误视频**：把 N2 与 N3 两段交换，得到 `[4,3,2,1]`（首对 4–3 相邻）；
- 两段视频使用**同一批源帧**，只改变操作顺序；30 帧、10 fps；
- 生成脚本：

```bash
python -I scripts/28_make_wrong_order.py --order 4,3,2,1 --name synthetic_wrong_order --also-correct
```

## 2. 推理结果

使用同相机微调模型（`runs/detect_adapt_cmp/weights/last.pt` + `runs/obb_adapt_cmp/weights/last.pt`，默认 observed-frame gate）：

| 视频 | 预期顺序 | 模型输出 | 判定 | 序列完全一致 |
|---|---|---|---|---|
| `synthetic_wrong_order_correct` | [4,2,3,1] | [4,2,3,1] | **OK（对角）** | 是 |
| `synthetic_wrong_order` | [4,3,2,1] | [4,3,2,1] | **WRONG（首对不是对角）** | 是 |

零样本基线模型在错误视频上同样输出 `[4,3,2,1]`，判定 WRONG。

## 3. 文件

- 原始合成视频：
  - `data/videos/synthetic_wrong_order.mp4`
  - `data/videos/synthetic_wrong_order_correct.mp4`
- 带检测框与判定的视频：
  - `outputs/model_synthetic_wrong_order_adapt.mp4`（WRONG）
  - `outputs/model_synthetic_wrong_order_correct_adapt.mp4`（OK）
  - `outputs/model_synthetic_wrong_order_base.mp4`（零样本，WRONG）
- 左右对照视频：`outputs/synthetic_order_side_by_side.mp4`
- 对照截图：`outputs/synthetic_order_sheet.jpg`
- 预期结果/元数据：
  - `outputs/synthetic_wrong_order_gt.json`
  - `outputs/synthetic_wrong_order_correct_gt.json`

## 4. 说明与局限

- 这是**人工构造**的负样本：把真实操作片段按错误顺序拼接，不是真实拍摄的错误装配视频；报告中必须注明。
- 片段切换处会有手/阀体姿态跳变；本次 dot tracker 跨跳变仍保持了螺母编号，因此输出的顺序与预期一致。
- 该视频用于验证**顺序判定/时序规则**，不改变检测模型；它不能替代真实错误顺序视频的演示。
- 如果教师要求真实错误视频，建议另拍一段 4 螺母故意按相邻顺序拧紧的短片；本构造视频可作为补充对照。

## 5. 最新优化模型结果（2026-12-08）

使用同相机适配的 detect/OBB + `crop_kpt_adapt last` + 严格接触门控（`--contact-gate --no-contact-fallback`）：

| 视频 | 序列 | 判定 | 接触帧（接受/拒绝/缺失/回退） |
|---|---|---|---|
| 正确对照 | [4,2,3,1] | **OK** | 14 / 12 / 2 / 0 |
| 错误视频 | [4,3,2,1] | **WRONG（首对不是对角）** | 16 / 9 / 2 / 0 |

- 正确顺序：`outputs/model_final_correct.mp4`
- 错误顺序：`outputs/model_final_wrong.mp4`
- 左右对照：`outputs/final_order_side_by_side.mp4`
- 截图：`outputs/final_order_sheet.jpg`

严格接触门控下，两个视频的顺序/判定与无门控一致，没有误删真实操作；错误视频仍正确判错。
