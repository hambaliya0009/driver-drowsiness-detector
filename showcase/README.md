# Driver Drowsiness Detection with YOLOv5: an end-to-end annotation and detection project

**HK** · Computer vision / data annotation portfolio

A camera watches the driver's face and a custom YOLOv5 model labels every frame **awake** or
**drowsy**. I collected the images, drew every bounding box myself, trained the detector by
transfer learning from COCO-pretrained weights, then audited my own labels and data split the way
a QA reviewer would. The same pipeline applies directly to mining safety: operator fatigue in
haul-truck cabs, and worker / vehicle detection on haul roads.

## What I did

| Stage | Work | Files |
|---|---|---|
| Data capture | 80 photos of my face, awake and drowsy, from a webcam burst (1 frame / 2 s) and a phone session | `FinalProject Folder/data/images` |
| Annotation | Drew boxes in **labelImg**, saved in **YOLO format** (`class x_center y_center width height`, normalised 0..1) | `data/labels/*.txt` |
| Transfer learning | Fine-tuned **YOLOv5s pretrained on COCO** (80 classes, 118k images) to 2 new classes | `yolov5/runs/train/exp*` |
| Label QA | Wrote a checker for missing labels, bad class ids, out-of-range boxes, tiny / duplicate boxes, plus a visual contact sheet | `showcase/tools/label_qa.py`, `qa_sheet_train.jpg` |
| Honest evaluation | Found train = val leakage, rebuilt the split by capture burst so near-duplicate frames never cross over | `make_split.py`, `HONEST_SCORE.md` |
| Format interchange | YOLO <-> **COCO JSON** converter, round-trip tested on all 62 training labels (0 mismatches) | `showcase/tools/convert_formats.py` |
| Site-safety demo | COCO-pretrained detection of people and vehicles, a person-near-vehicle proximity rule, and automatic **pre-labels** in YOLO and COCO formats | `showcase/tools/coco_demo.py`, `demo_output/` |

## Annotation details

- **Classes:** `0 awake`, `1 drowsy` (cleaned from an inherited 17-class list; see below).
- **Box rule (written after the QA review):** one box per face, forehead to chin, ear to ear.
- **Counts:** 78 labelled images, 40 awake / 38 drowsy; 1 box per image; boxes cover 11% to 47% of the frame (median 20%).
- **Split:** 62 train / 16 validation, the last ~20% of every capture burst held out.

### Problems my own QA found, and what I did

| Finding | Why it matters | Fix |
|---|---|---|
| 15 unused tutorial classes in `classes.txt`, labels using ids 15 and 16 | Wrong class map silently trains the wrong head size and confuses every downstream tool | Remapped to a clean 2-class list |
| 2 images with no label file | Treated as background by YOLO: a "drowsy" face taught as "nothing here" | Excluded from the split; flagged for labelling |
| Train and validation were the same folder | The ~0.99 mAP from early runs measured memory, not accuracy | Burst-aware split, retrained and re-scored |
| Box extent differs slightly between capture sessions | Inconsistent boxes add noise to localisation | Box rule written down for future labelling |

## Results

Retrained on the clean split (run `yolov5/runs/train/honest_split`: YOLOv5s, 320 px, batch 16,
150 epochs, 62 training photos) and scored on the 16 held-out photos.

| Metric (val, 16 images) | awake (8) | drowsy (8) | all (16) |
|---|---|---|---|
| Precision | 0.993 | 0.992 | 0.993 |
| Recall | 1.000 | 1.000 | 1.000 |
| mAP@0.5 | 0.995 | 0.995 | 0.995 |
| mAP@0.5:0.95 | 0.975 | 0.951 | 0.963 |

All 16 held-out photos were classified correctly, including one taken a day later, and so were the
2 photos that were never labelled. **Read this as "no errors on 16 test photos of one person in one
setting", not as 99.5% accuracy in general.** It shows the model learned awake vs drowsy rather than
memorising frames; it says nothing yet about other drivers, night driving or a car interior.
Earlier runs reported a similar mAP50 but were validated on their own training images, so those
numbers proved nothing. Full write-up: `FinalProject Folder/HONEST_SCORE.md`.

## YOLO and COCO, in one paragraph each

**YOLO format** stores one text file per image, one line per object: class id, then box centre x, y and
width, height, all divided by the image size. Class ids start at 0 and index into `classes.txt` /
the `names:` list in the dataset YAML, which is why a stale class list is a real bug.

**COCO** is both a dataset (80 everyday classes including *person, car, truck, bus, traffic light, stop sign*)
and an annotation format: a single JSON with `images`, `annotations` and `categories`, boxes as
`[x_min, y_min, width, height]` in pixels, category ids that usually start at 1 and can have gaps.
YOLOv5's `yolov5s.pt` is pretrained on COCO, so its backbone already knows edges, faces and people;
fine-tuning only has to learn the new classes, which is why 62 images were enough to train at all.

## How this maps to mining

| This project | Mining / heavy machinery |
|---|---|
| Awake / drowsy driver | Operator fatigue monitoring in haul trucks and loaders |
| COCO *person* detection | Workers on foot near machines, underground or on surface |
| Proximity rule in the demo | Collision-avoidance zones around vehicles |
| YOLO boxes | Vehicles, rocks / debris, signs on haul roads |
| Not boxes | Road lanes and haul-road edges: polylines or segmentation masks |
| Burst-aware split | Split by shift, site or camera, never random frames from one video |
| Model pre-labels + human correction | Faster, more consistent annotation at volume |

## Run it

See **[RUN_ON_YOUR_PC.md](RUN_ON_YOUR_PC.md)** (Windows and Mac) and `requirements.txt`.
Improvement backlog: **[IMPROVEMENTS.md](IMPROVEMENTS.md)**.

## Tools

Python, PyTorch, YOLOv5 (Ultralytics), OpenCV, labelImg, Jupyter, Pillow, pandas.
