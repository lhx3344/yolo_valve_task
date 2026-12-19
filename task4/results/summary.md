# 任务四实验结果汇总

## 检测指标（独立测试族）

| model | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| detect | 0.730 | 0.782 | 0.812 | 0.447 |
| obb | 0.906 | 0.814 | 0.856 | 0.642 |


## 视频序列判定

| video | GT sequence | pred sequence | verdict | exact | frame agree |
|---|---|---|---|---|---|
| correct (part1) | [4, 2, 3, 1] | [4, 2, 3, 1] | OK | True | 0.936 |
| wrong (clipA) | [4, 3, 2] | [4, 3, 2] | WRONG | True | 1.000 |


## 法兰四点固定距离（诊断）

| run | frames | side(px) | diag(px) | diag/side | std |
|---|---|---|---|---|---|
| oracle correct | 60 | 114.0 | 161.22 | 1.4142 | 0.0002 |
| oracle wrong | 30 | 114.39 | 161.76 | 1.4142 | 0.0001 |
| model correct | 59 | 113.61 | 160.66 | 1.4142 | 0.0 |
| model wrong | 30 | 113.62 | 160.69 | 1.4142 | 0.0 |

## 对比实验

![compare](compare.png)

原始数据：`D:/task_yolo/task4\outputs\compare.csv`
