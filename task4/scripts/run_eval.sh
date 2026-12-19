#!/usr/bin/env bash
# Full evaluation after training: detection metrics, sequence inference, comparison.
set -e
cd "$(dirname "$0")/.."
PY="D:/python-learn/pythonProject/.venv/Scripts/python.exe"

"$PY" -I scripts/07_eval_detection.py

"$PY" -I scripts/06_infer.py --video data/videos/test_720_clipB_part1.mp4
"$PY" -I scripts/06_infer.py --video data/videos/test_720_clipA.mp4

"$PY" -I scripts/08_eval_sequence.py \
  --video test_720_clipB_part1 \
  --pred-json outputs/model_test_720_clipB_part1.json \
  --pred-csv  outputs/model_test_720_clipB_part1.csv \
  --out outputs/sequence_eval_part1.json

"$PY" -I scripts/08_eval_sequence.py \
  --video test_720_clipA \
  --pred-json outputs/model_test_720_clipA.json \
  --pred-csv  outputs/model_test_720_clipA.csv \
  --out outputs/sequence_eval_clipA.json

"$PY" -I scripts/10_compare.py
"$PY" -I scripts/11_report_assets.py
echo "ALL DONE"
