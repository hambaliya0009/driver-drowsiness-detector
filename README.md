# Driver drowsiness detector

**[▶ Try the live demo](https://YOUR-USERNAME.github.io/driver-drowsiness-detector/)** (runs in your browser, nothing to install)

An in-car safety idea: a camera watches the driver's face, a YOLOv5 model labels each frame **awake** or
**drowsy**, and if the driver looks drowsy for 2 seconds in a row it raises a pull-over alert with a sound.

![Live demo raising a pull-over alert](docs/img/live_alert.png)

## What's interesting here

* **Custom dataset, labelled by hand.** 80 webcam photos labelled with bounding boxes in YOLO format (LabelImg),
  then checked with a small QA script (`tools/label_qa.py`).
* **Honest evaluation.** The first notebook validated on its own training images (~99% mAP that meant nothing).
  `training/make_split.py` builds a proper held-out split. On 16 held-out photos the model made no errors
  (mAP50 0.995, mAP50-95 0.963). It is still one person in one room, which is why the next part exists.
* **Runs in the browser.** The model is exported to ONNX and run with ONNX Runtime Web, so the demo is a free
  static page on GitHub Pages. Camera video never leaves the visitor's device.
* **Human-in-the-loop learning.** When the model is wrong, a visitor can (optionally) send a snapshot with the
  right label and a box they draw. It goes to a private queue. I review every photo; only approved photos are added
  to the training set, and a retrained model goes live **only if it scores at least as well on held-out photos**.

```
visitor corrects a mistake ─► private queue (Supabase) ─► I approve or reject ─► approved photos in YOLO format
                                                                                         │
     website (GitHub Pages) ◄── new model, only if it scores better ◄── retrain.py ◄─────┘
```

| | |
|---|---|
| ![Correction form](docs/img/correction.png) | ![Owner review queue](docs/img/review_queue.png) |

## Privacy

Opt-in only, adults only, own face only, and the consent text is shown before anything is sent. No names or
accounts. Every submitter gets a delete code. Unreviewed photos are deleted after 30 days. The web page can only
*add* photos to the private bucket: it cannot read, list or change them (see `supabase/setup.sql`).
The original training photos are not in this repository.

## Repository layout

| Folder | What's in it |
|---|---|
| `docs/` | The public website (GitHub Pages): `index.html`, `app.js`, the ONNX model and ONNX Runtime Web |
| `app/` | Owner tools for my PC: `app.py` (review queue, Gradio), `retrain.py`, `storage.py`, tests |
| `supabase/` | `setup.sql`: the private table, bucket and access rules for submissions |
| `training/` | Train/validation split script, dataset config, results of the honest run |
| `notebooks/` | The original training notebooks (outputs cleared) |
| `tools/` | Annotation helpers: label QA sheet, YOLO ⇄ COCO converter, webcam runner, COCO demo |
| `showcase/` | Write-up made for an annotation role: run guide, improvement ideas, portfolio page |

## Run it yourself

* **Website locally:** `cd docs && python -m http.server 8000`, then open http://localhost:8000
* **Owner tool / retraining:** see [HOSTING_GUIDE.md](HOSTING_GUIDE.md).
* **Tests:** `cd app && pip install -r requirements.txt && python -m pytest tests -q`

## Limits

Trained on one person, so expect mistakes on other faces, glasses, beards, night lighting and car interiors.
It's a portfolio project, **not a safety device**. Don't use it while driving.

## Credits and licence

Built on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) (AGPL-3.0), so this project is AGPL-3.0 too.
Browser inference by [ONNX Runtime Web](https://onnxruntime.ai) (MIT).
