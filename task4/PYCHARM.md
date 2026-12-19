# 在 PyCharm 中运行任务四

## 1. 打开项目

`File → Open`，选择 **`D:\task_yolo\task4`**（推荐，工程根目录）。
如果打开的是 `D:\task_yolo`，把 `task4` 标记为 Sources Root 也可以。

## 2. 配置解释器（关键）

`File → Settings (Ctrl+Alt+S) → Project: task4 → Python Interpreter → Add Interpreter → Add Local Interpreter → Existing`，选择：

```
D:\python-learn\pythonProject\.venv\Scripts\python.exe
```

这个 venv 里已有 ultralytics 8.4.191 + torch 2.14.1+cu126 + CUDA。

在 PyCharm 底部 **Python Console** 验证：

```python
import torch, ultralytics
print(torch.__version__, torch.cuda.is_available())
print(ultralytics.__version__)
```

应输出 `2.14.1+cu126 True` 和 `8.4.191`。如果 `No module named ultralytics`，说明选错了解释器。

## 3. 一键运行（推荐）

右键 **`run_in_pycharm.py` → Run 'run_in_pycharm'**。

- 不带参数：跑正确 demo `data/videos/test_720_clipB_part1.mp4`，结果写到 `outputs/model_test_720_clipB_part1.*`。
- 只检查环境：在 Run Configuration 的 Parameters 里填 `--check`。

这个启动器会自动：
- 使用当前解释器（`sys.executable`）；
- 把工作目录设为 `D:\task_yolo\task4`；
- 设置 `PYTHONIOENCODING=utf-8`；
- 调用 `scripts/06_infer.py`。

## 4. 跑自己的测试视频

`Run → Edit Configurations → 选中 run_in_pycharm → Parameters`：

```text
--video "D:/你的路径/test.mp4"
```

可选参数：

| 参数 | 用途 |
|---|---|
| `--adapted` | 使用 `runs/detect_adapt_cmp/weights/last.pt` + `runs/obb_adapt_cmp/weights/last.pt`（clipA 同相机 25–32 帧微调；相机接近时明显更好） |
| `--tta` | detect 模型开 TTA（mAP 有提升，OBB 不支持） |
| `--dot-fallback` | OBB 检测不到 4 个法兰点时，用 4 个螺母中心回退初始化 |
| `--require-turn` | 方向门槛（连续视频可开；稀疏片段可能误删） |
| `--contact` | 裁剪关键点接触门控 + fallback（保守） |
| `--contact-strict` | 裁剪关键点接触门控 + 严格模式（当前测试片段最佳） |
| `--extra "--min-observed 1 --min-obs-ratio 0.15"` | 透传其他 `06_infer.py` 参数 |

示例：

```text
--video "D:/考核/测试视频.mp4" --adapted --tta
--video "D:/考核/测试视频.mp4" --adapted --contact
--video "D:/考核/测试视频.mp4" --adapted --contact-strict
```

**工作目录必须设为 `D:\task_yolo\task4`**（Run Configuration 的 Working directory）。否则相对路径 `data/videos/...` 会找不到。

输出：`outputs/model_<视频名>.mp4/.csv/.json`。中文视频名会自动转为 ASCII 输出名，视频读取也做了 ASCII 缓存兼容。

## 5. 直接运行各脚本

新建 Python Run Configuration，Script path 选脚本，Working directory 统一为 `D:\task_yolo\task4`：

| 目的 | 脚本 | Parameters 示例 |
|---|---|---|
| 视频推理 | `scripts/06_infer.py` | `--video data/videos/test_720_clipB_part1.mp4` |
| 训练 detect | `scripts/03_train.py` | `--task detect --imgsz 1280 --epochs 100 --batch 4` |
| 训练 OBB | `scripts/03_train.py` | `--task obb --imgsz 1280 --epochs 100 --batch 4` |
| 测试集指标 | `scripts/07_eval_detection.py` | 无 |
| 单个权重测试 | `scripts/14_eval_one.py` | `--task obb --weights runs/obb_1280/weights/best.pt --out outputs/eval.json` |
| 序列对比 | `scripts/08_eval_sequence.py` | `--video test_720_clipB_part1 --pred-json outputs/model_test_720_clipB_part1.json --pred-csv outputs/model_test_720_clipB_part1.csv` |
| 对比实验 | `scripts/10_compare.py` | 无 |
| 结果汇总 | `scripts/13_opt_compare.py` | 无 |

脚本内部已经 `sys.path.insert(.../src)`，**不需要**在 PyCharm 里加 `-I` 参数。

## 6. 训练注意事项

- `03_train.py` 里 `device=0` 是硬编码；有 GPU 直接用，显存 8GB 建议 `--batch 4`，OOM 就降到 2。
- 训练前确认数据集存在：`data/detect`、`data/obb`（由 `01_prepare_datasets.py` 生成）。
- 训练日志和权重在 `runs/<name>/`，PyCharm 打开 `results.csv` 即可看指标。
- 想复现同域适配实验：先按 `data/obb_adapt.yaml` 准备好裁剪/目标相机数据，再：
  ```text
  --task obb --data data/obb_adapt.yaml --model runs/obb_1280/weights/best.pt --lr0 5e-4 --freeze 10 --epochs 30 --name obb_adapt_cmp
  ```

## 7. 常见问题

| 现象 | 原因/解决 |
|---|---|
| `No module named 'ultralytics'` | 解释器选成了系统 Python；换成 `.venv\Scripts\python.exe` |
| `FileNotFoundError: data/videos/...` | Working directory 不是 `D:\task_yolo\task4` |
| `UnicodeEncodeError: 'gbk' codec ...` | Run Configuration → Environment variables 加 `PYTHONIOENCODING=utf-8` |
| OpenCV 打不开中文路径视频 | `06_infer.py` 已自动硬链接/复制到 ASCII 缓存；用最新代码 |
| `CUDA out of memory` | 降低 `--batch`；不要同时开训练和推理 |
| `ValueError: Invalid CUDA 'device=0' requested ... torch.cuda.is_available(): False` | 解释器是 CPU-only torch（例如 `D:naconda3\envs\yolo`）。换成本文档的 `.venv` 才有 GPU；最新 `06_infer.py` 已支持自动回退 CPU，但会非常慢 |
| `run_eval.sh` 无法运行 | 它是 bash 脚本；用 Git Bash，或在 PyCharm 里逐个运行 Python 脚本 |
| 测试视频里扳手悬空误报 | 保持默认 observed-frame gate（`--min-observed 2 --min-obs-ratio 0.25`）；遮挡严重时适当降低 |

## 8. 推荐配置

- **教师新视频（相机未知）**：`--video ...`（零样本 n 权重）。
- **相机与 clipA 接近**：`--video ... --adapted`（对比结果见 `results/adapt_comparison.md`）。
- **螺母/法兰点很小、OBB 偶尔漏点**：加 `--dot-fallback`。
- **显存/速度允许且只在意 detect 指标**：加 `--tta`。
- **连续 30fps 视频、想用方向过滤回位**：加 `--require-turn`；稀疏抽帧视频不建议。
