"""COCO-pretrained YOLOv5 demo for site-safety scenes + model-assisted pre-labelling.

1. Runs the stock YOLOv5s model (trained on the 80-class COCO dataset) on your images.
2. Keeps only classes that matter on a mine or road site (person, vehicles, signs).
3. Draws a red PROXIMITY warning when a person box comes close to a vehicle box
   (a toy version of a collision-avoidance rule; distance is in pixels, not metres).
4. Saves the detections as pre-labels in BOTH formats, so an annotator only has to
   correct boxes instead of drawing every one from scratch:
     - YOLO txt (one per image) + classes.txt  -> open the folder in labelImg
     - COCO JSON (instances format)            -> import into CVAT / Label Studio

Usage (from the showcase/tools folder):
  python coco_demo.py --source path/to/images --yolov5 "../../FinalProject Folder/yolov5"
"""
import argparse
import json
import os

import cv2
import torch


# YOLOv5 checkpoints are full pickled models. PyTorch 2.6+ refuses them by default
# (weights_only=True). These are your own / official Ultralytics weights, so allow it.
_torch_load = torch.load
torch.load = lambda *args, **kw: _torch_load(*args, **{**kw, "weights_only": False})

SITE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
                "traffic light", "stop sign", "fire hydrant"]
VEHICLES = {"car", "motorcycle", "bus", "truck", "train", "bicycle"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def near(a, b, margin):
    """True if box a, grown by margin pixels, overlaps box b. Boxes are x1,y1,x2,y2."""
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="folder of images (or a single image)")
    ap.add_argument("--yolov5", default="../../FinalProject Folder/yolov5", help="local yolov5 folder")
    ap.add_argument("--weights", default=None, help="defaults to yolov5s.pt inside the yolov5 folder")
    ap.add_argument("--out", default="coco_demo_out")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--margin", type=int, default=40, help="pixel gap that counts as 'too close'")
    a = ap.parse_args()

    weights = a.weights or os.path.join(a.yolov5, "yolov5s.pt")
    model = torch.hub.load(a.yolov5, "custom", path=weights, source="local")
    model.conf = a.conf
    keep_ids = [i for i, n in model.names.items() if n in SITE_CLASSES]
    model.classes = keep_ids
    yolo_id = {n: k for k, n in enumerate(SITE_CLASSES)}

    files = [a.source] if os.path.isfile(a.source) else sorted(
        os.path.join(a.source, f) for f in os.listdir(a.source) if f.lower().endswith(IMG_EXT))
    os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": n, "supercategory": "site"} for i, n in enumerate(SITE_CLASSES)]}

    for img_id, path in enumerate(files, 1):
        img = cv2.imread(path)
        H, W = img.shape[:2]
        det = model(img[..., ::-1]).pandas().xyxy[0]  # model wants RGB
        people = det[det["name"] == "person"]
        vehicles = det[det["name"].isin(VEHICLES)]
        alerts = 0
        lines = []
        for _, d in det.iterrows():
            box = [int(d.xmin), int(d.ymin), int(d.xmax), int(d.ymax)]
            danger = d["name"] == "person" and any(
                near(box, [v.xmin, v.ymin, v.xmax, v.ymax], a.margin) for _, v in vehicles.iterrows())
            alerts += danger
            col = (0, 0, 255) if danger else ((0, 200, 0) if d["name"] == "person" else (255, 140, 0))
            cv2.rectangle(img, box[:2], box[2:], col, 3)
            cv2.putText(img, f"{d['name']} {d.confidence:.2f}", (box[0], max(20, box[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            bw, bh = box[2] - box[0], box[3] - box[1]
            lines.append(f"{yolo_id[d['name']]} {(box[0] + bw / 2) / W:.6f} {(box[1] + bh / 2) / H:.6f} {bw / W:.6f} {bh / H:.6f}")
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id,
                                        "category_id": yolo_id[d["name"]] + 1, "bbox": [box[0], box[1], bw, bh],
                                        "area": bw * bh, "iscrowd": 0, "score": round(float(d.confidence), 3)})
        if alerts:
            cv2.rectangle(img, (0, 0), (W, 50), (0, 0, 255), -1)
            cv2.putText(img, f"PROXIMITY WARNING: {alerts} person(s) near a vehicle", (12, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        name = os.path.basename(path)
        cv2.imwrite(os.path.join(a.out, name), img)
        with open(os.path.join(a.out, "labels", os.path.splitext(name)[0] + ".txt"), "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        coco["images"].append({"id": img_id, "file_name": name, "width": W, "height": H})
        print(f"{name}: {len(people)} person, {len(vehicles)} vehicle, {alerts} proximity alert(s)")

    with open(os.path.join(a.out, "labels", "classes.txt"), "w") as fh:
        fh.write("\n".join(SITE_CLASSES) + "\n")
    json.dump(coco, open(os.path.join(a.out, "prelabels_coco.json"), "w"), indent=1)
    print(f"\nAnnotated images, YOLO pre-labels and prelabels_coco.json saved in {a.out}/")


if __name__ == "__main__":
    main()
