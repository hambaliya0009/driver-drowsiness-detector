"""Convert between YOLO txt labels and COCO JSON (instances format).

YOLO:  one .txt per image, one line per object:  class x_center y_center width height
       (all normalised 0..1, class ids start at 0)
COCO:  one JSON file with "images", "annotations", "categories";
       bbox = [x_min, y_min, width, height] in PIXELS, category ids usually start at 1.

Usage:
  python convert_formats.py yolo2coco --images IMG_DIR --labels LBL_DIR --classes classes.txt --out annotations.json
  python convert_formats.py coco2yolo --coco annotations.json --out LBL_DIR
Only needs Pillow.
"""
import argparse
import json
import os

from PIL import Image, ImageOps

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def yolo2coco(a):
    names = [l.strip() for l in open(a.classes) if l.strip()]
    coco = {
        "info": {"description": "Converted from YOLO labels"},
        "images": [],
        "annotations": [],
        "categories": [{"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(names)],
    }
    ann_id = 1
    for img_id, f in enumerate(sorted(x for x in os.listdir(a.images) if x.lower().endswith(IMG_EXT)), 1):
        W, H = ImageOps.exif_transpose(Image.open(os.path.join(a.images, f))).size
        coco["images"].append({"id": img_id, "file_name": f, "width": W, "height": H})
        lbl = os.path.join(a.labels, os.path.splitext(f)[0] + ".txt")
        if not os.path.exists(lbl):
            continue
        for line in open(lbl):
            p = line.split()
            if len(p) != 5:
                continue
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            bw, bh = w * W, h * H
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": c + 1,
                "bbox": [round(x * W - bw / 2, 2), round(y * H - bh / 2, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2), "iscrowd": 0,
            })
            ann_id += 1
    json.dump(coco, open(a.out, "w"), indent=1)
    print(f"Wrote {a.out}: {len(coco['images'])} images, {len(coco['annotations'])} boxes, {len(names)} categories")


def coco2yolo(a):
    coco = json.load(open(a.coco))
    cat_ids = sorted(c["id"] for c in coco["categories"])
    to_yolo = {cid: i for i, cid in enumerate(cat_ids)}  # COCO ids can have gaps (e.g. 1..90 for 80 classes)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    os.makedirs(a.out, exist_ok=True)
    per_img = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd"):
            continue
        per_img.setdefault(ann["image_id"], []).append(ann)
    for img in coco["images"]:
        W, H = img["width"], img["height"]
        lines = []
        for ann in per_img.get(img["id"], []):
            x, y, w, h = ann["bbox"]
            lines.append(f"{to_yolo[ann['category_id']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        with open(os.path.join(a.out, os.path.splitext(img["file_name"])[0] + ".txt"), "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
    with open(os.path.join(a.out, "classes.txt"), "w") as fh:
        fh.write("\n".join(names[c] for c in cat_ids) + "\n")
    print(f"Wrote {len(coco['images'])} label files and classes.txt to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("yolo2coco")
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--classes", required=True)
    p.add_argument("--out", default="annotations.json")
    q = sub.add_parser("coco2yolo")
    q.add_argument("--coco", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    yolo2coco(a) if a.cmd == "yolo2coco" else coco2yolo(a)
