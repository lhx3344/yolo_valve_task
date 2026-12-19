import sys, os
sys.path.insert(0, r'D:\task_yolo\task4\src')
import cv2
from models import ModelBundle
from event_logic import TemporalConfig
from pipeline import Pipeline

VIDEO = r'C:\Users\liuhanxi\Desktop\WIN_20261209_22_02_33_Pro.mp4'
QUAD = [(600.0, 300.0), (739.0, 303.0), (750.0, 433.0), (585.0, 433.0)]
ROOT = r'D:\task_yolo\task4'

def frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok: break
        yield f
    cap.release()

bundle = ModelBundle(
    os.path.join(ROOT, r'runs\detect_adapt_cmp\weights\last.pt'),
    os.path.join(ROOT, r'runs\obb_adapt_cmp\weights\last.pt'),
    device='auto', imgsz=1280, det_conf=0.25, obb_conf=0.15,
    crop_kpt_weights=os.path.join(ROOT, r'runs\crop_kpt_adapt\weights\last.pt'))

def obs_iter():
    for fr in frames(VIDEO):
        obs = bundle.detect(fr)
        obs['dots'] = [dict(xy=p, conf=1.0) for p in QUAD]
        yield obs

cfg = TemporalConfig()
pipe = Pipeline(cfg, contact_gate=True, contact_fallback=False)
res = pipe.analyze(obs_iter())
print('sequence 0-based:', res['sequence'])
print('sequence 1-based:', [n + 1 for n in res['sequence']])
print('full:', [n + 1 for n in res['full_sequence']])
print('verdict:', res['verdict'])
for r in res['runs']:
    print(f"  frames {r['start']}-{r['end']} nut={r['nut']} {r['direction']} {r['accum_deg']}deg conf={r['consistency']}")
print('occlusion:', res.get('occlusion_stats'))
print('contact:', res.get('contact_stats'))
