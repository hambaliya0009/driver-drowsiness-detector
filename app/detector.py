"""Awake/drowsy face detector that runs the YOLOv5 model exported to ONNX.

ONNX Runtime is used instead of PyTorch so the hosted demo stays small and fast on a
free CPU server (no torch download, about 30 MB of model instead of a 2 GB install).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["awake", "drowsy"]
COLORS = {"awake": (40, 180, 60), "drowsy": (220, 40, 40)}  # RGB


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the original image


class Detector:
    def __init__(self, model_path: str, conf: float = 0.5, iou: float = 0.45):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])  # 320 for this model
        self.conf = conf
        self.iou = iou

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = round(h * r), round(w * r)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (self.size - nh) // 2
        left = (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def predict(self, rgb: np.ndarray) -> list[Detection]:
        """rgb: HxWx3 uint8 image in RGB order. Returns detections, best first."""
        if rgb is None:
            return []
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        rgb = rgb[..., :3]
        canvas, r, left, top = self._letterbox(rgb)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: x})[0][0]  # (N, 5 + classes)
        obj = out[:, 4:5]
        scores_all = out[:, 5:] * obj
        cls_idx = scores_all.argmax(1)
        scores = scores_all[np.arange(len(out)), cls_idx]
        keep = scores >= self.conf
        if not keep.any():
            return []
        xywh, scores, cls_idx = out[keep, :4], scores[keep], cls_idx[keep]
        boxes = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                          xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
        # Class-agnostic NMS: the app only ever shows one face state per face.
        idx = cv2.dnn.NMSBoxes(
            [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
            scores.tolist(), self.conf, self.iou)
        idx = np.array(idx).flatten()
        h, w = rgb.shape[:2]
        dets = []
        for i in idx:
            x1, y1, x2, y2 = boxes[i]
            x1, x2 = [(v - left) / r for v in (x1, x2)]
            y1, y2 = [(v - top) / r for v in (y1, y2)]
            dets.append(Detection(CLASSES[int(cls_idx[i])], float(scores[i]),
                                  (float(max(0, x1)), float(max(0, y1)), float(min(w, x2)), float(min(h, y2)))))
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets


def draw(rgb: np.ndarray, dets: list[Detection], dashed: bool = False) -> np.ndarray:
    out = np.ascontiguousarray(rgb[..., :3]).copy()
    t = max(2, round(min(out.shape[:2]) / 200))
    for d in dets:
        color = COLORS.get(d.cls, (255, 200, 0))
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t, cv2.LINE_AA if not dashed else cv2.LINE_4)
        label = f"{d.cls} {d.conf:.0%}" if d.conf < 1.0 else d.cls
        fs = max(0.5, t / 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    return out
