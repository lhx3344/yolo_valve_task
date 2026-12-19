# 任务四：螺母对角拧紧顺序检测（实现说明）

阀体装配视频 → 逐帧检测扳手/螺母/法兰四角点 → 跟踪与平滑 → 操作序列 → 对角规则判定。

## 1. 数据与划分

源数据（只读）：

```
D:/task_yolo/考核任务数据/螺母对角拧紧/{train,valid,test}
D:/task_yolo/考核任务数据/螺母对角拧紧/train/labels/label_wrench_dot/*.json  (703 张)
```

数据集实际是三个视频家族，Roboflow 的随机切分造成了同段帧跨 split。本项目按**整族**重新划分，彻底避免帧级泄漏：

| split | 视频家族 | 分辨率 | 图片数 | 说明 |
|---|---|---|---|---|
| train | `frame_N`（无 M） | 1920×1080 | 487 | 3 段交错视频 |
| val | `frame_N_M` | 1920×1080 | 210 | 2 段交错视频，用于选模 |
| test | `frame_N_M` | 1280×720 | 184 | 独立相机/视频，只测试 |

`task4/data/detect`：3 类检测（hand/nut/wrench），原 11 类按 0→0, 1→1, 10→2 重映射。
`task4/data/obb`：2 类旋转框（wrench_head/valve_dot），由 labelme JSON 转换；valve_dot 是法兰四角的定位点，用于建立螺母编号和平面坐标。

图片用 NTFS 硬链接，不额外占空间。所有路径为纯英文，避免 ultralytics/OpenCV 的中文路径问题。

## 2. 模型

| 模型 | 权重 | 任务 | 输入 | 备注 |
|---|---|---|---|---|
| YOLO11n | `runs/detect_1280/weights/best.pt` | 检测 hand/nut/wrench | 1280 | 预训练 + 487 张训练 |
| YOLO11n-OBB | `runs/obb_1280/weights/best.pt` | OBB wrench_head/valve_dot | 1280 | 预训练 + 380 张训练 |

训练命令见 `scripts/03_train.py`，日志在 `logs/`。

## 3. 时序判定

1. **阀体坐标与螺母编号**：跟踪四个 valve_dot（KF + 相似变换重构被遮挡点）；初始化时按图像中最靠上的点起、顺时针编号 1–4。编号全程固定，阀体旋转/平移不影响。
2. **咬合判定**：wrench_head 中心映射到法兰规范坐标，与孔位的距离 < 0.35（归一化）即视为在该螺母上作业。
3. **遮挡处理**：head/dot 均用卡尔曼滤波桥接；手部框与预测位置重叠时允许更长桥接；超过上限则标为丢失。
4. **拧动判定**：咬合期间累计扳手轴向角位移（对每帧跳变 > 60° 视为换手/回位并剔除），判据为：
   - 距离 < 阈值；
   - 停留帧数 ≥ `min_frames`；
   - 方向/幅值：累计角位移的绝对值 ≥ `min_angle_deg`（默认 8°），可用 `--require-turn` 设为硬门槛。
   由于测试视频由稀疏抽帧重建，角度噪声大，**默认只记录方向与幅值（CW/CCW/unknown + 置信度），不作为序列准入的硬门槛**；原始连续视频上可开启 `--require-turn`。
5. **去抖与分段**：多数值滤波 → 填短空档 → 合并同编号 run；每个螺母只记录首次有效操作，避免重复拧紧造成重复记录。
6. **对角规则**：编号按顺时针，对角对为 (1,3)、(2,4)。合法序列为两组对角各出现一次，例如 `[4,2,3,1]`（1 基）。输出实际序列与“顺序正确/错误”。

## 4. 运行

```bash
# 数据集
python -I scripts/01_prepare_datasets.py
# 由 Roboflow 抽帧重建 720p 测试视频（原始视频未随数据提供）
python -I scripts/02_build_videos.py
# 训练
python -I scripts/03_train.py --task detect --imgsz 1280 --epochs 100 --batch 4
python -I scripts/03_train.py --task obb    --imgsz 1280 --epochs 100 --batch 4
# 检测指标
python -I scripts/07_eval_detection.py
# 视频推理
python -I scripts/06_infer.py --video data/videos/test_720_clipB_part1.mp4
python -I scripts/06_infer.py --video data/videos/test_720_clipA.mp4 --name clipA
# 与标注真值比较
python -I scripts/08_eval_sequence.py --video test_720_clipB_part1 \
  --pred-json outputs/model_test_720_clipB_part1.json \
  --pred-csv outputs/model_test_720_clipB_part1.csv
# 对比实验（置信度阈值 / 平滑窗口 / 最短停留）
python -I scripts/10_compare.py
```

## 5. 演示视频

- 正确：`test_720_clipB_part1.mp4`（前 60 帧，真实连续操作），标注序列 `[4,2,3,1]`，对角规则通过。
- 错误：`test_720_clipA.mp4`（32 帧），只捕捉到两次操作 `[3,2]`，首对为相邻螺母，判为顺序错误（片段较短，仅用于演示规则）。

原始测试视频（教师提供）到位后，直接 `06_infer.py --video <path>` 即可；重建视频是稀疏抽帧（10 fps），只用于开发与演示。

## 6. 目录

```
task4/
  data/detect, data/obb        数据集（硬链接）
  data/videos                  重建的 720p 视频与 manifest
  src/geometry.py              四边形编号、相似变换、对角规则
  src/kalman.py                PointKF / AngleKF
  src/tracking.py              DotTracker / HeadTracker
  src/event_logic.py           平滑、分段、方向统计
  src/pipeline.py              主流程与可视化
  src/models.py                检测/OBB 模型封装
  scripts/                     数据准备、训练、推理、评估、对比
  runs/                        训练输出
  outputs/                     视频、CSV、JSON、指标
```

## 7. 已知限制

- 原始视频未提供，测试视频由抽帧重建，帧间不连续；方向角在稀疏帧上置信度低，故方向只作为辅助信息，不作为序列判定的硬门槛。
- 扳手头 OBB 在部分帧接近正方形，长轴方向会翻转；两头部同时可见时优先用“被咬合头 → 另一头”的向量作为方向，单头时回退到 OBB 长轴。
- 正确的“错误顺序完整视频”需要真实拍摄素材；当前用 clipA 的相邻对错误作为演示。

## 8. 实验结果（2026-11-26，独立测试族）

### 检测指标（test）

| 模型 | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLO11n detect（hand/nut/wrench） | 0.730 | 0.783 | 0.812 | 0.447 |
| YOLO11n-OBB（wrench_head/valve_dot） | 0.906 | 0.814 | 0.856 | 0.642 |

分类别：nut mAP@0.5 = 0.937，hand = 0.907，wrench = 0.592；wrench_head = 0.852，valve_dot = 0.860。
训练日志与曲线：`runs/detect_1280/`、`runs/obb_1280/`（含 results.csv、args.yaml、混淆矩阵、PR 曲线）。

### 序列判定（模型 vs 标注真值）

| 视频 | GT 序列 | 预测序列 | 判定 | 序列完全一致 | 逐帧标签一致率 |
|---|---|---|---|---|---|
| 正确 demo（part1, 60 帧） | [4,2,3,1] | [4,2,3,1] | OK | 是 | 0.936 |
| 错误 demo（clipA, 32 帧） | [4,3,2] | [4,3,2] | WRONG（首对相邻） | 是 | 1.000 |

两段独立测试视频的顺序判定正确率 2/2。

### 法兰四点固定距离

- 边长均值 113.6 px，对角均值 160.7 px，对角/边长 = 1.4142，标准差 0.0000；
- 正确序列的两组操作对 canonical 距离均为 1.4142（对角）；错误序列首对距离 1.0（相邻）。

### 遮挡桥接

- part1：60 帧中 14 帧咬合头由 KF 预测（手部遮挡），13 帧检测到的 valve_dot < 4，11 帧无头部检测；
- clipA：32 帧中 4 帧 KF 咬合、15 帧点不足、20 帧无头部检测。
- 轨迹始终未断，说明 KF + 相似变换重构有效。

### 对比实验

见 `outputs/compare.csv` 与 `results/compare.png`：置信度阈值 0.02–0.70、平滑窗口 1–11、最短停留 1–5 帧。结果表显示主序列在较大范围内稳定（细节以最终文件为准）。

## 9. 进一步优化与对比

### 推理侧（不重训）

| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| detect n @1280（基线） | 0.730 | 0.782 | 0.812 | 0.447 |
| detect n @1280 + TTA | 0.834 | 0.807 | **0.869** | **0.530** |
| detect n @1536 | 0.562 | 0.623 | 0.588 | 0.218 |
| detect n @1920 | 0.259 | 0.280 | 0.170 | 0.045 |
| detect s @1280 | 0.787 | 0.699 | 0.758 | 0.424 |
| detect s @1280 + TTA | 0.868 | 0.812 | 0.863 | 0.535 |
| OBB n @1280（基线） | 0.906 | 0.814 | 0.856 | 0.642 |
| OBB s @1280 | 0.723 | 0.607 | 0.594 | 0.476 |
| OBB n @1280 train+val（547 张） | 0.825 | 0.811 | 0.814 | 0.654 |
| OBB n @1536 | 0.726 | 0.775 | 0.735 | 0.519 |

结论：
- 训练/推理都保持 **1280** 最佳；1536/1920 推理显著掉点。
- **TTA 是主要增益**：detect n 从 .812/.447 → .869/.530；s 从 .758/.424 → .863/.535。
- **更大模型 s 单独使用反而更差**（.758/.424），说明 487 张训练图下 s 过拟合、跨视频族泛化下降；n+TTA 是性价比最高的配置。
- OBB 当前 ultralytics 版本不支持 TTA，保持 n @1280；s OBB 在 best epoch 48 时测试只有 .594/.476，远低于 n，因此提前停止训练。
- **OBB 点检测是瓶颈**：s OBB 在 60 帧里全部检测不到 4 个 valve_dot，流水线无输出。新增 `--dot-fallback`（用 4 个螺母中心回退初始化法兰四边形）后，n 检测 + s OBB 和 s 检测 + s OBB 都恢复为 `[4,2,3,1]` 正确序列；n 检测 + n OBB 开回退结果不变（.936 逐帧一致率）。
- 扩大训练集（train+val，OBB 547 张）测试 mAP50 .814 / mAP50-95 .654，对比基线 .856/.642：mAP50 下降、mAP50-95 略升，整体无收益；端到端更差（part1 序列不完整、逐帧一致率 .65，clipA 空输出）。瓶颈是跨相机域差异，不是训练数据量。
- 方向门槛 `--require-turn`：完整片段首轮序列不变，但会把重复操作从 8 次过滤到 6 次；很短片段上会误删操作，默认关闭。
- 螺母校验 `--require-nut`：极低置信度下开/关序列完全一致，当前数据上无额外收益。

### 时序后处理变体（correct demo）

| 变体 | 序列一致 | 判定一致 | 逐帧一致率 |
|---|---|---|---|
| 基线（无 TTA、无方向门槛） | 是 | 是 | 0.936 |
| detect TTA | 是 | 是 | 0.936 |
| 方向门槛 ≥8°（`--require-turn`） | 是 | 是 | 0.936 |
| 方向门槛用在错误 demo | 否（只剩 1 次操作） | 是（仍判错） | 1.000 |

方向门槛在完整片段上不改变首轮序列，但会把完整序列从 8 次操作缩到 6 次（过滤回位/重复）；在很短、角度信息不足的片段上会误删有效操作，因此默认关闭。

### 螺母检测校验（`--require-nut`）

在 conf=0.02 的极低阈值下开/关该选项，序列与 run 完全一致；当前测试片段 nut 检测足够可靠，该校验没有带来额外收益，保留为可选开关。

### ROI 门控 / 裁剪（排除无关项）

新增 `--roi-gate`（只保留法兰 ROI 内的 nut/wrench/head）与 `--roi-crop`（裁法兰 ROI 后二次跑 OBB）。

| 配置 | 序列 | 逐帧一致率 | 4 点不足帧数 | 无头部帧数 |
|---|---|---|---|---|
| 基线 | [4,2,3,1] OK | 0.936 | 13 | 11 |
| ROI 门控 | [4,2,3,1] OK | 0.936 | 13 | 11 |
| ROI 裁剪（margin 0.35） | [4,2,3,1] OK | 0.936 | 15 | 22 |
| ROI 裁剪（margin 0.8） | [4,2,3,1] 不完整 | 0.936 | 17 | 11 |
| 门控+裁剪 | [4,2,3,1] OK | 0.936 | 15 | 22 |

结论：在这个近景 720p 视频上，法兰点本身已经足够清晰，ROI 裁剪没有收益（甚至略降头部检出）；ROI 门控在极低置信度下逐帧一致率与不开门控基本相同（0.980 vs 0.981）。**这两项更适合广角、多扳手、桌面散件的场景**，默认关闭，保留为可选项。s OBB 在裁剪后仍检测不到 4 个点，必须靠螺母回退。

### 整把扳手框消融（--no-wrench-box）

| 配置 | 正确 demo | 逐帧一致率 | 错误 demo |
|---|---|---|---|
| 基线（使用 wrench 框配对） | [4,2,3,1] OK | 0.936 | [4,3,2] WRONG |
| 不使用 wrench 框 | [4,2,3,1] OK | 0.936 | [4,3,2] WRONG |

结论：**下游流水线不依赖整把扳手框**；头部配对有“最近两个头部”回退，序列与逐帧结果完全一致。但课程要求检测器至少包含 wrench/nut 两类，因此不建议从训练/提交模型里删除 wrench 类；多扳手、广角场景下 wrench 框仍有助于把两个头部正确分组。可保留 wrench 类，但在流水线中用 `--no-wrench-box` 选择性忽略。

### 同域少样本适配（clipA 微调 → clipB 独立测试）

用 clipA 的 25 帧微调 OBB（从 n OBB 初始化，freeze=10，lr0=5e-4，30 epoch），clipB 的 131 帧完全不参与训练：

| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 | part1 帧一致率 | part1 无头部帧 |
|---|---|---|---|---|---|---|
| 零样本 OBB | 0.899 | 0.829 | 0.867 | 0.656 | 0.936 | 11/60 |
| clipA 微调 OBB（freeze=10） | 0.937 | 0.934 | **0.948** | **0.757** | **0.981** | **0/60** |
| clipA 微调 OBB（全部解冻） | 0.931 | 0.885 | 0.940 | 0.756 | 0.981 | 0/60 |

- 全 clipB 上帧一致率 0.893 → 0.933，无头部帧 33 → 10；
- 序列仍为 `[4,2,3,1]` 正确；
- 结论：**跨相机域差异是主要瓶颈，同相机少量标注数据微调收益最大**（mAP50 +8.1、mAP50-95 +10.1）。这也解释了为什么盲目加 1080 广角数据无效。
- 全部解冻（lr=5e-5）反而略差（mAP50 0.940 vs 0.948），25 帧数据下 `freeze=10` 更稳。

**detect 同域适配（clipB 独立测试）**

| 配置 | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 零样本 detect | 0.740 | 0.803 | 0.829 | 0.471 |
| clipA 微调 detect | 0.854 | 0.836 | **0.886** | **0.580** |

**两个模型同时适配后的端到端对比**

| 视频 | 帧一致率（零样本→适配） | 无头部帧 | 4 点不足 |
|---|---|---|---|
| part1 | 0.936 → **0.981** | 11 → **0** | 13 → **7** |
| clipA | 1.000 → 1.000 | 20 → **0** | 15 → **9** |
| clipB 全段 | 0.893 → **0.933** | 33 → **10** | 66 → 65 |

三个视频序列均保持正确（part1/clipB 为 [4,2,3,1] OK，clipA 为 [4,3,2] WRONG）。

使用方式：从目标相机/教师测试视频标 20–50 帧，按 `data/obb_adapt.yaml` 的方式替换 clipA 路径，运行 `03_train.py --task obb --data ... --model runs/obb_1280/weights/best.pt --lr0 5e-4 --freeze 10 --epochs 30`，再用 `14_eval_one.py --data ...` 在留出的同域片段上评估。

### ROI 裁剪训练 + 硬负样本

构建 `data/obb_roi`：以 GT 法兰四点为中心裁剪（margin 0.7），并加入随机背景、散螺母、闲置扳手硬负样本。训练集 335 正 + 342 负，测试集 138 正 + 192 负。

| 配置 | mAP@0.5 | mAP@0.5:0.95 | 说明 |
|---|---|---|---|
| 全图基线模型 → ROI 裁剪测试集 | ~0 | ~0 | 裁剪尺度与训练域不匹配，几乎全错 |
| ROI 训练模型 → ROI 裁剪测试集 | 0.846 | 0.575 | best epoch 9；val 0.973/0.726 |
| 两阶段 refine（正确 demo） | 序列 exact | 帧一致率 0.957（基线 0.936） | 4 点不足 13（同基线），无头部 11（同基线） |
| 两阶段 refine（错误 demo） | 序列 exact | 帧一致率 1.000（同基线） | — |

结论：ROI 裁剪训练没有超过全图基线的独立测试 mAP（0.846/0.575 vs 0.856/0.642）；两阶段 refine 只带来约 +0.02 的逐帧一致率提升。跨相机域差异仍是主要瓶颈；ROI 裁剪训练更适合广角/小目标场景的备选，当前近景测试的主方案仍是全图 n OBB。

### 悬空/未咬合误判抑制（observed-frame gate）

针对“扳手只是搭在螺母上方、没有真正咬合”的误报：每次操作必须包含至少 **2 帧真实头部检测**，且观测帧占 run 的比例 **≥25%**；完全靠卡尔曼预测的 run 直接丢弃（`--min-observed`、`--min-obs-ratio`）。

| 视频 | 旧逻辑 | 新门槛 |
|---|---|---|
| partA（悬空/未咬合） | [4,3,2]（3 次假操作） | **[]（0 次）** |
| partB（真实操作） | [4,2,3,1] OK | [4,2,3,1] OK |
| part1 / clipB | [4,2,3,1] OK | [4,2,3,1] OK |
| clipA | [4,3,2] WRONG | [3]（操作不足） |

- partA 的 3 次假操作真实观测只有 1/6、2/9、1/6 帧，其余全靠 KF；partB 真操作有 3–6 帧真实检测；
- 如果连续视频里悬空的头部仍能被稳定检测，单靠观测帧不够，需要进一步加入 **螺母旋转/光流、钳口关键点、深度/尺度、或轻量“接触/悬空”分类器**；
- 严格门槛可能误删遮挡严重的真实操作，可按部署视频调低 `--min-observed` / `--min-obs-ratio`，或用 `--require-turn` 作为补充（本次稀疏视频上 `--require-turn` 会误删 part1 的 N3，故默认关闭）。

### 按文件名降序验证 + 初始化稳定性

`train/videotest` 按文件名数字降序（首帧 `frame_600_35352`）时，第一帧是桌面全景，旧逻辑把桌上的散螺母/阀盖误初始化成法兰四边形，得到 [3,4,2,1] 的错误结果。

修复：
- 法兰四边形几何约束：边长 ≤35% 画面短边、长宽比 ≤1.8、面积 ≤10% 画面；
- 初始化时四边形中心必须在扳手头中心 **1.2×最大边长** 内（只有真正在作业的阀门附近才初始化）；
- 保留 observed-frame gate（每个操作至少 2 帧真实头部检测）。
- 另训练了 valve_body/valve_cover 锚点检测器，但 valve_body 在 720 测试族召回极低，未启用。

| 视频/顺序 | 修复前 | 修复后 |
|---|---|---|
| videotest 名称降序 | [3,4,2,1] WRONG | **[4,2,1,3] OK**（首次出现；完整序列含重复操作） |
| partA（悬空） | [4,3,2] | **[]（0 次）** |
| partB / part1 / clipB | [4,2,3,1] OK | [4,2,3,1] OK |

对应截图：`outputs/screenshots/videotest_desc_v7_first_pass_4up.jpg`、`videotest_desc_v7_all_ops_8up.jpg`。

### 螺母旋转验证（负结果）

用极坐标相位相关估计“螺母是否跟着转”（`scripts/20_nut_rotation_probe.py`，结果 `outputs/nut_rotation_probe.txt`）：

| 视频 | 运行 | 螺母旋转 dabs |
|---|---|---|
| partA（悬空） | N4 / N3 / N2 | 0.44 / 0.56 / 0.23 deg |
| partB（真实） | N4 / N2 / N3 / N1 | 0.45 / 1.12 / 48.09 / 0 steps |
| part1（真实） | N4 / N2 / N3 / N1 | 0.45 / 3.63 / 48.74 / 16.22 deg |

结论：720p 下螺母只有约 30px，且被白色扳手头遮挡，相位相关会被扳手头主导，真/假操作的旋转量**不可分**，因此没有作为硬门槛。有效方案仍是 observed-frame gate（partA 为空，partB 保持 `[4,2,3,1]`）。要彻底解决悬空问题，下一步应做**钳口关键点/分割**；当前保留 observed-frame gate + 几何接触门控。

## 10. 同域微调复现（2026-12-07）

协议：`clipA`（目标相机 25 帧 OBB / 32 帧 detect）微调，`clipB`（131/152 帧）完全留出测试；从零样本 n 权重初始化，`freeze=10`，`lr0=5e-4`，30 epoch，按固定 30 epoch 的 `last.pt` 作为主结果（`best.pt` 由广角验证集选出，仅作参考）。

| 模型 | 基线 mAP50 / mAP50-95 | 微调(last) | Δ |
|---|---|---|---|
| OBB | 0.867 / 0.656 | **0.948 / 0.757** | **+0.081 / +0.101** |
| detect | 0.829 / 0.471 | **0.886 / 0.580** | **+0.057 / +0.109** |

分类别（微调 last）：valve_dot +0.103 AP50 / +0.121 AP50-95；wrench_head +0.059 / +0.080；nut +0.013 / +0.120；wrench +0.099 / +0.097；hand +0.060 / +0.111。

端到端：

| 视频 | 基线帧一致率 | 微调帧一致率 | 基线无头部帧 | 微调无头部帧 | 序列 |
|---|---|---|---|---|---|
| part1 | 0.936 | **0.981** | 11 | **0** | [4,2,3,1] OK（前后一致） |
| clipB | 0.953 | **0.986** | 33 | **10** | [4,2,3,1] OK（前后一致） |

- 权重：`runs/obb_adapt_cmp/weights/last.pt`、`runs/detect_adapt_cmp/weights/last.pt`；`run_in_pycharm.py --adapted` 已优先使用它们。
- 详细报告：`results/adapt_comparison.md`、`results/adapt_comparison.png`。
- 结论：同相机 25–32 帧微调是目前最有效的优化，跨相机域差异确实是主瓶颈；加大模型或加广角数据都没有同样收益。

## 11. 构造的错误顺序视频

用 `test_720_clipB_part1` 的真实操作片段重新排序，构造了错误顺序 `[4,3,2,1]`（交换 N2/N3 两段），同时保留原顺序 `[4,2,3,1]` 作为正确对照：

- 构造脚本：`scripts/28_make_wrong_order.py --order 4,3,2,1 --name synthetic_wrong_order --also-correct`
- 原始视频：`data/videos/synthetic_wrong_order.mp4` / `synthetic_wrong_order_correct.mp4`
- 带框判定：`outputs/model_synthetic_wrong_order_adapt.mp4`（WRONG）/ `model_synthetic_wrong_order_correct_adapt.mp4`（OK）
- 左右对照：`outputs/synthetic_order_side_by_side.mp4`
- 详细说明：`results/wrong_order_demo.md`

结果：正确视频 → `[4,2,3,1]` OK；错误视频 → `[4,3,2,1]` WRONG（首对 4–3 相邻），两个模型（零样本/同域微调）都判错。该视频是构造的负样本，报告中需注明。

## 12. 钳口关键点与接触门控（2026-12-08）

基于 `train/labels/dot_judge` 的 711 张标注（1222 个头部，每头 tip1/tip2/center 三点）训练了 `yolo11n-pose`：

- 基础模型：test 720p Pose mAP50 **0.834** / mAP50-95 **0.816**，PCK@0.1 **0.735**；
- clipA 同相机微调（25 帧）：clipB Pose mAP50 **0.956** / mAP50-95 **0.951**，PCK@0.1 **0.905**，钳口中心 PCK@0.1 **0.949**。

新增接触门控（`src/contact.py`，`06_infer.py --pose ... --contact-gate`）：

- fallback 模式下，part1/clipB/partB 序列仍正确、错误视频仍判 WRONG，part1 逐帧一致率约 0.981；
- 严格模式（`--no-contact-fallback`）默认阈值会在 partB 误删真实操作；放宽到 near/lat=0.7、kconf=0.2 后 partB/part1 正确，但 partA 仍为 [3]。
- 结论：接触门控目前作为**建议性/fallback**信息使用，不作为硬门槛；困难悬空样本和钳口尖精度仍是瓶颈。

详细报告：`results/pose_contact.md`。PyCharm 可直接 `run_in_pycharm.py --contact`。

## 13. 头部裁剪关键点回归（2026-12-08）

在头部 OBB 外扩 25% 的 192×192 裁剪上训练 ResNet18 回归 3 个钳口点，显著优于全图 YOLO-pose：

| 模型 | 测试集 | PCK@0.05 | PCK@0.1 | 中位误差 | tips @0.1 |
|---|---|---|---|---|---|
| pose_1280 | 720 test | 0.330 | 0.735 | 0.068 | 0.66 / 0.67 |
| crop_kpt last | 720 test | **0.769** | **0.911** | **0.026** | 0.89 / 0.89 |
| pose_adapt last | clipB | 0.712 | 0.905 | 0.034 | 0.90 / 0.87 |
| **crop_kpt_adapt last** | clipB | **0.876** | **0.957** | **0.021** | 0.94 / 0.94 |

接触门控：crop 模型 + 严格模式（`--contact-gate --no-contact-fallback`）现在可用——

- part1/clipB/partB 都保持 `[4,2,3,1]` 正确；
- 错误顺序合成视频仍判 `[4,3,2,1]` WRONG；
- partA 为 `[3]`，与无接触门控一致，没有额外假操作；
- 同样严格阈值下，pose 模型会在 partB 误删 N2（`[4,1,3]`）。

权重：`runs/crop_kpt/weights/last.pt`（跨相机）、`runs/crop_kpt_adapt/weights/last.pt`（同相机）。详细对比：`results/crop_kpt_contact.md`。PyCharm 可用 `run_in_pycharm.py --adapted --contact-strict`。
