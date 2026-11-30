# Run the project on your own PC

Written for **Windows**. Mac differences are in *italics*. Allow about 20 minutes,
most of it downloading PyTorch.

## 1. Install Python

Install **Python 3.11** from https://www.python.org/downloads/ .
On Windows, tick **"Add python.exe to PATH"** on the first installer screen.
*Mac: the python.org installer works too; afterwards use `python3` wherever this guide says `python`.*

Check it in a new terminal (Windows: open **PowerShell**; *Mac: open **Terminal***):

```
python --version
```

## 2. Put the folders side by side

Download both project folders into one parent folder, for example `Documents\DrowsinessProject`:

```
DrowsinessProject\
  FinalProject Folder\    <- the original project (notebooks, data, yolov5, weights)
  showcase\               <- this folder (tools, demo, portfolio)
```

The scripts find the model and weights with `../../FinalProject Folder/...`, so keep this layout.

## 3. Create a virtual environment and install

```
cd $HOME\Documents\DrowsinessProject
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r showcase\requirements.txt
```

*Mac:* `cd ~/Documents/DrowsinessProject`, `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -r showcase/requirements.txt`

If PowerShell says running scripts is disabled, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

NVIDIA GPU (optional, faster training): first run the install command from
https://pytorch.org/get-started/locally , then the `pip install -r` line.

## 4. Live drowsiness detection from the webcam

```
cd showcase\tools
python run_webcam.py --weights "../../FinalProject Folder/yolov5/runs/train/honest_split/weights/best.pt"
```

A window opens with an *awake* or *drowsy* box on your face. Press **q** to quit.
Wrong camera? add `--camera 1`. *Mac: allow camera access for Terminal in System Settings > Privacy & Security > Camera.*

These are the weights trained on the honest split (see `HONEST_SCORE.md`).

## 5. COCO site-safety demo + automatic pre-labels

```
python coco_demo.py --source "../../FinalProject Folder/yolov5/data/images" --out demo_out
```

Point `--source` at any folder of your own photos (a road, a car park, a construction site).
It keeps only site-relevant COCO classes (person, car, truck, bus, ...), flags people close to a vehicle,
and writes `demo_out/labels/*.txt` (YOLO) plus `demo_out/prelabels_coco.json` (COCO).
Open `demo_out` in labelImg to correct the boxes: that is model-assisted annotation.

## 6. Annotation tools

Label quality check (prints problems and writes a contact sheet image):

```
python label_qa.py --images "../../FinalProject Folder/data/images" --labels "../../FinalProject Folder/data/labels" --classes "../../FinalProject Folder/data/labels/classes.txt" --sheet qa_original.jpg
```

YOLO to COCO JSON and back:

```
python convert_formats.py yolo2coco --images "../../FinalProject Folder/data_split/images/train" --labels "../../FinalProject Folder/data_split/labels/train" --classes "../../FinalProject Folder/data_split/classes.txt" --out coco_train.json
python convert_formats.py coco2yolo --coco coco_train.json --out yolo_again
```

## 7. Retrain on the honest split (optional, slow on CPU)

```
cd "..\..\FinalProject Folder\yolov5"
python train.py --img 640 --batch 8 --epochs 100 --data dataset_split.yml --weights yolov5s.pt
python val.py --data dataset_split.yml --weights runs/train/<new exp>/weights/best.pt --img 640
```

Results land in `runs/train/expN/`: `results.png`, `confusion_matrix.png`, `PR_curve.png` are good portfolio images.

## 8. Opening the original notebook

```
cd "$HOME\Documents\DrowsinessProject\FinalProject Folder"
jupyter notebook ObjDetectionFinalProject.ipynb
```

Skip the `pip install` / `git clone` cells (already done), and run this cell **before** any `torch.hub.load`:

```python
import torch
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{**k, "weights_only": False})
```

## Troubleshooting

| Error | Fix |
|---|---|
| `Weights only load failed` | PyTorch 2.6+ change. The new scripts handle it; in the notebook add the cell above. |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` |
| `No module named 'ultralytics'` | `pip install ultralytics` |
| `Could not open camera 0` | Close Zoom/Teams, try `--camera 1`, check camera permission. |
| `pyqt5==5.14.1` fails | Use `pip install pyqt5` (any recent version) or use Label Studio / CVAT. |
| Very slow | Normal on CPU for training. Detection should still run at a few frames per second. |
