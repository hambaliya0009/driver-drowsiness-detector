"""Label quality check for a YOLO-format dataset.

What it checks (the things an annotation reviewer looks for):
  - images with no label file, and label files with no image
  - empty label files (fine for true negatives, but worth confirming)
  - malformed lines (not 5 numbers) and class ids outside classes.txt
  - box coordinates outside 0..1, and boxes that spill past the image edge
  - tiny boxes (likely mis-clicks) and exact duplicate boxes
  - class balance and box size statistics
It also writes a contact sheet (qa_sheet.jpg): every image with its boxes
drawn and class names written on, so a human can eyeball label quality fast.

Usage:
  python label_qa.py --images ../data_split/images/train --labels ../data_split/labels/train --classes ../data_split/classes.txt
Only needs Pillow (pip install pillow).
"""
import argparse
import collections
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
COLORS = [(0, 200, 83), (255, 61, 0), (41, 121, 255), (255, 193, 7), (170, 0, 255), (0, 188, 212)]


def read_labels(path):
    boxes, problems = [], []
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                problems.append(f"line {n}: expected 5 values, got {len(parts)}")
                continue
            try:
                c = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                problems.append(f"line {n}: not numeric")
                continue
            boxes.append((c, x, y, w, h))
    return boxes, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--sheet", default="qa_sheet.jpg")
    ap.add_argument("--min-box", type=float, default=0.01, help="flag boxes smaller than this fraction of the image area")
    a = ap.parse_args()

    names = [l.strip() for l in open(a.classes) if l.strip()]
    imgs = {os.path.splitext(f)[0]: f for f in os.listdir(a.images) if f.lower().endswith(IMG_EXT)}
    lbls = {os.path.splitext(f)[0] for f in os.listdir(a.labels) if f.endswith(".txt") and f != "classes.txt"}

    issues = collections.defaultdict(list)
    for stem in sorted(set(imgs) - lbls):
        issues["image has no label file"].append(imgs[stem])
    for stem in sorted(lbls - set(imgs)):
        issues["label file has no image"].append(stem + ".txt")

    class_count = collections.Counter()
    areas = []
    thumbs = []
    for stem in sorted(set(imgs) & lbls):
        boxes, problems = read_labels(os.path.join(a.labels, stem + ".txt"))
        for p in problems:
            issues["malformed line"].append(f"{stem}.txt {p}")
        if not boxes and not problems:
            issues["empty label file (no objects)"].append(stem + ".txt")
        seen = set()
        for c, x, y, w, h in boxes:
            if c < 0 or c >= len(names):
                issues["class id not in classes.txt"].append(f"{stem}.txt id={c}")
            else:
                class_count[names[c]] += 1
            if not all(0 <= v <= 1 for v in (x, y, w, h)):
                issues["coordinate outside 0..1"].append(stem + ".txt")
            if x - w / 2 < -1e-3 or x + w / 2 > 1 + 1e-3 or y - h / 2 < -1e-3 or y + h / 2 > 1 + 1e-3:
                issues["box spills past image edge"].append(stem + ".txt")
            if w * h < a.min_box:
                issues["tiny box (possible mis-click)"].append(f"{stem}.txt area={w*h:.4f}")
            key = (c, round(x, 4), round(y, 4), round(w, 4), round(h, 4))
            if key in seen:
                issues["duplicate box"].append(stem + ".txt")
            seen.add(key)
            areas.append(w * h)
        thumbs.append((os.path.join(a.images, imgs[stem]), boxes))

    used_ids = {i for i, n in enumerate(names) if class_count[n]}
    unused = [n for i, n in enumerate(names) if i not in used_ids]

    print(f"Images: {len(imgs)}   label files: {len(lbls)}   boxes: {sum(class_count.values())}")
    print("Class balance:", ", ".join(f"{n}={class_count[n]}" for n in names if class_count[n]) or "none")
    if unused:
        print(f"Classes in classes.txt never used ({len(unused)}): {', '.join(unused)}")
    if areas:
        areas.sort()
        print(f"Box area (fraction of image): min {areas[0]:.3f}  median {areas[len(areas)//2]:.3f}  max {areas[-1]:.3f}")
    print()
    if not issues:
        print("No label problems found.")
    for k, v in issues.items():
        print(f"[{len(v)}] {k}")
        for item in v[:10]:
            print("     ", item)
        if len(v) > 10:
            print(f"      ... and {len(v) - 10} more")

    # contact sheet
    if thumbs:
        tw = 240
        cols = min(8, len(thumbs))
        rows = math.ceil(len(thumbs) / cols)
        cells = []
        for path, boxes in thumbs:
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            im.thumbnail((tw, tw))
            d = ImageDraw.Draw(im)
            W, H = im.size
            for c, x, y, w, h in boxes:
                col = COLORS[c % len(COLORS)]
                d.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], outline=col, width=3)
                label = names[c] if 0 <= c < len(names) else f"id{c}?"
                d.rectangle([(x - w / 2) * W, (y - h / 2) * H - 14, (x - w / 2) * W + 7 * len(label) + 6, (y - h / 2) * H], fill=col)
                d.text(((x - w / 2) * W + 3, (y - h / 2) * H - 13), label, fill=(255, 255, 255))
            cells.append(im)
        sheet = Image.new("RGB", (cols * tw, rows * tw), (24, 24, 24))
        for i, im in enumerate(cells):
            r, c = divmod(i, cols)
            sheet.paste(im, (c * tw + (tw - im.width) // 2, r * tw + (tw - im.height) // 2))
        sheet.save(a.sheet, quality=88)
        print(f"\nContact sheet written to {a.sheet}")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
