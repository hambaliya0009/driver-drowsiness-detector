# Improvement list: drowsiness detector, seen through an annotation job

Everything below was checked against the actual files in `FinalProject Folder`.
Items marked **(done)** have new files you can show; nothing original was overwritten.

## A. Annotation and dataset quality (the part the job is about)

1. **Class map hygiene (done).** `data/labels/classes.txt` and `yolov5/dataset.yml` list 17 classes,
   15 of them left over from a tutorial (dog, meatballs, cavity...), and every label uses ids 15/16.
   `data_split/` remaps them to a clean `0 = awake, 1 = drowsy`. *Job lesson:* one frozen class list
   per project, checked before any labelling starts.
2. **Two photos were never labelled (found by `tools/label_qa.py`).**
   `awake.eef0199c...jpg` and `drowsy.fd37d136...jpg`. Label them or remove them.
3. **Train and validation were the same folder (done).** Every old run was tested on photos it trained on.
   `make_split.py` holds out the last 20% of each capture burst (62 train / 16 val). Retrained run
   `honest_split`: mAP50 0.995, mAP50-95 0.963, all 16 held-out photos correct. That is 16 photos of one
   person, so the next step is more variety (item 5), not more tuning. See `HONEST_SCORE.md`.
4. **Write a labelling guideline.** From the QA contact sheet, phone-session boxes run from hairline
   to chin, while some webcam boxes include more hair or neck. Both are reasonable, but they should be
   the same. A one-page rule ("forehead to chin, ear to ear, include glasses") fixes it. *(Judgement
   from looking at `qa_sheet_train.jpg`, not a measured number.)*
5. **More variety.** One person, two rooms, daylight only, no car interior. A real system needs
   several drivers, night / infrared, glasses and sunglasses, and the in-cab camera angle.
   Mining equivalent: underground lighting, dust, rain, night shifts, glare from headlights.
6. **Hard negatives.** Looking down at a phone or the dashboard looks like "drowsy" with eyes down.
   Collect and label those as awake so the model learns the difference.
7. **Model-assisted pre-labelling (done).** `tools/coco_demo.py` runs the COCO-pretrained YOLOv5s,
   and saves its boxes as YOLO txt and COCO JSON, so an annotator corrects instead of drawing from scratch.
8. **COCO JSON interchange (done).** `tools/convert_formats.py` converts YOLO <-> COCO, round-trip
   tested on all 62 training labels with zero mismatches. Lets the data move between labelImg, CVAT,
   Label Studio and any COCO-based training code.

## B. Model and system

9. **Retrain on the honest split, then tune.** 640 px input (the notebook trained at 320), compare
   epochs using the held-out mAP50-95, not training loss.
10. **Alert logic over time.** One frame is noisy; alert only when "drowsy" persists (~1.5 s).
    A draft exists in `ObjDetectionFinalProject_with_alarm.ipynb`, paused for now.
11. **Edge deployment.** `yolov5/export.py` can produce ONNX / TensorRT for an in-cab device.

## C. Code fixes for running it today

12. Notebook cell 34 loads `runs/train/exp2/...` and cell 35 a file name that does not exist in `data/images`.
13. PyTorch 2.6+ refuses YOLOv5 checkpoints unless `weights_only=False` (handled in the new scripts).
14. `pyqt5==5.14.1` in the old requirements does not install on modern Python; `pkg_resources`
    needs `setuptools<81`. Both handled in `showcase/requirements.txt`.

## How this maps to the mining job

| This project | Mining / heavy-machinery equivalent |
|---|---|
| Driver fatigue (awake/drowsy) | Haul-truck and loader operator fatigue monitoring in the cab |
| COCO "person" class, pretrained | Pedestrian / worker detection around machines |
| Proximity rule in `coco_demo.py` | Collision-avoidance zones around trucks |
| Bounding boxes in YOLO format | Objects on haul roads: rocks, debris, vehicles, signs |
| (not covered by boxes) | Road lanes and haul-road edges need polylines or segmentation masks, not boxes |
| Burst-aware train/val split | Split by shift / site / camera, never random frames from one video |
