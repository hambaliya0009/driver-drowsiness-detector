"""Live awake/drowsy detection from your webcam with the custom-trained YOLOv5 model.

Usage (from the showcase/tools folder):
  python run_webcam.py --weights "../../FinalProject Folder/yolov5/runs/train/honest_split/weights/best.pt"
Press q to quit. Use --camera 1 if the wrong camera opens.
(The pull-over alarm lives in ObjDetectionFinalProject_with_alarm.ipynb and is not part of this script.)
"""
import argparse

import cv2
import numpy as np
import torch


# YOLOv5 checkpoints are full pickled models. PyTorch 2.6+ refuses them by default
# (weights_only=True). These are your own / official Ultralytics weights, so allow it.
_torch_load = torch.load
torch.load = lambda *args, **kw: _torch_load(*args, **{**kw, "weights_only": False})

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--yolov5", default="../../FinalProject Folder/yolov5")
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--conf", type=float, default=0.5)
a = ap.parse_args()

model = torch.hub.load(a.yolov5, "custom", path=a.weights, source="local")
model.conf = a.conf
cap = cv2.VideoCapture(a.camera)
if not cap.isOpened():
    raise SystemExit(f"Could not open camera {a.camera}. Try --camera 1, and allow camera access for your terminal.")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    results = model(frame[..., ::-1])  # BGR -> RGB
    out = np.ascontiguousarray(np.squeeze(results.render())[..., ::-1])
    cv2.imshow("Drowsiness detector (q to quit)", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
