"""Retrain the detector on the original photos plus every approved submission.

Only photos the owner approved in the Review tab are used. Pending or rejected ones never are.

The new model replaces the live one only if it is at least as good:
  * on the original 16 held-out photos (may drop by at most --tolerance, default 0.02 mAP50-95), and
  * on a held-out slice of approved photos (about 1 in 5, chosen by ID so it never changes),
    which measures what we actually care about: faces other than the original person.

Run it on your own PC (a GPU helps but a CPU is fine for a few hundred photos):

  python retrain.py                         # uses ./submissions (local testing)
  (with SUPABASE_URL and SUPABASE_SECRET_KEY set)  python retrain.py   # uses the public demo's queue

If the new model wins, it replaces ../docs/model/best.onnx. Commit and push that file and the website
uses the new model a minute later (see GITHUB_GUIDE.md). The old model is kept in models_archive/.
The original photos and YOLOv5 code are NOT in the git repo; by default they are read from
"../../FinalProject Folder" (the folder next to your repo). Point elsewhere with --yolov5 / --base-data.

Useful flags: --epochs 60  --min-new 10  --force  --dry-run (build the dataset and stop)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent / "FinalProject Folder"  # sits next to the repo folder

ap = argparse.ArgumentParser()
ap.add_argument("--yolov5", default=str(PROJECT / "yolov5"))
ap.add_argument("--base-data", default=str(PROJECT / "data_split"), help="original split: images/{train,val}")
ap.add_argument("--weights", default=None, help="model to fine-tune and compare against (default: current champion)")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--imgsz", type=int, default=320)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="", help="'' = auto, 'cpu', or '0' for the first GPU")
ap.add_argument("--min-new", type=int, default=10, help="skip if fewer new approved photos since last run")
ap.add_argument("--tolerance", type=float, default=0.02)
ap.add_argument("--force", action="store_true", help="train even if there are few new photos")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

sys.path.insert(0, str(HERE))
from storage import export_approved, open_store  # noqa: E402

WORK = HERE / "retrain_work"
RUNS = HERE / "retrain_runs"
STATE_FILE = HERE / "retrain_state.json"
state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {
    "champion": str(PROJECT / "yolov5/runs/train/honest_split/weights/best.pt"), "trained_on": 0, "history": []}
champion = a.weights or state["champion"]
if not Path(champion).exists():
    sys.exit(f"Model to start from not found: {champion}\nPass it with --weights path/to/best.pt")

# Modern PyTorch / NumPy shims for the bundled (older) YOLOv5 code. Same fixes as HONEST_SCORE.md.
ENV = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
SHIM = "import numpy as np; np.trapz = getattr(np, 'trapz', None) or np.trapezoid; import runpy, sys; "


def yolo(script: str, *args: str):
    code = SHIM + f"sys.argv = {[script, *args]!r}; runpy.run_path({script!r}, run_name='__main__')"
    print("+", script, " ".join(args), flush=True)
    subprocess.run([sys.executable, "-c", code], cwd=a.yolov5, env=ENV, check=True)


def evaluate(weights: str, yaml_path: Path) -> float:
    """mAP50-95 of a model on one dataset yaml, via YOLOv5's val.py (run in a subprocess)."""
    out = WORK / f"eval-{hashlib.md5((weights + str(yaml_path)).encode()).hexdigest()[:8]}.json"
    code = SHIM + (
        f"sys.path.insert(0, '.'); import json, val; "
        f"r = val.run(data={str(yaml_path)!r}, weights={weights!r}, imgsz={a.imgsz}, batch_size=16, "
        f"device={a.device!r}, task='val', plots=False, project={str(WORK / 'val')!r}, exist_ok=True); "
        f"json.dump({{'map50': r[0][2], 'map': r[0][3]}}, open({str(out)!r}, 'w'))")
    subprocess.run([sys.executable, "-c", code], cwd=a.yolov5, env=ENV, check=True)
    return json.loads(out.read_text())["map"]


def write_yaml(path: Path, train: list[Path], val: list[Path]):
    path.write_text(json.dumps({"train": [str(p) for p in train], "val": [str(p) for p in val],
                                "nc": 2, "names": ["awake", "drowsy"]}, indent=1))  # JSON is valid YAML


# 1. Pull approved photos and split them (1 in 5 held out, decided by ID hash so it is stable).
if WORK.exists():
    shutil.rmtree(WORK)
raw = WORK / "approved_all"
n = export_approved(open_store(), raw)
print(f"{n} approved photos in the store, {n - state['trained_on']} new since the last training run.")
if n - state["trained_on"] < a.min_new and not a.force:
    sys.exit(f"Fewer than {a.min_new} new approved photos. Nothing to do (use --force to train anyway).")

for part in ("train", "val"):
    for kind in ("images", "labels"):
        (WORK / f"approved_{part}" / kind).mkdir(parents=True, exist_ok=True)
for img in sorted((raw / "images").glob("*.jpg")):
    part = "val" if int(hashlib.sha256(img.stem.encode()).hexdigest(), 16) % 5 == 0 else "train"
    shutil.copy(img, WORK / f"approved_{part}/images" / img.name)
    shutil.copy(raw / "labels" / f"{img.stem}.txt", WORK / f"approved_{part}/labels" / f"{img.stem}.txt")

base = Path(a.base_data).resolve()
new_train = WORK / "approved_train/images"
new_val = WORK / "approved_val/images"
has_new_val = any(new_val.glob("*.jpg"))
train_yaml, orig_val_yaml, new_val_yaml = WORK / "train.yaml", WORK / "val_original.yaml", WORK / "val_new.yaml"
write_yaml(train_yaml, [base / "images/train", new_train], [base / "images/val"] + ([new_val] if has_new_val else []))
write_yaml(orig_val_yaml, [base / "images/train"], [base / "images/val"])
if has_new_val:
    write_yaml(new_val_yaml, [base / "images/train"], [new_val])
print(f"Train: {len(list((base / 'images/train').glob('*.jpg')))} original + {len(list(new_train.glob('*.jpg')))} "
      f"approved. Held out: 16 original + {len(list(new_val.glob('*.jpg')))} approved.")
if a.dry_run:
    sys.exit("Dry run: dataset built in retrain_work/, stopping before training.")

# 2. Fine-tune the current champion.
name = time.strftime("retrain-%Y%m%d-%H%M%S")
yolo("train.py", "--img", str(a.imgsz), "--batch", str(a.batch), "--epochs", str(a.epochs),
     "--data", str(train_yaml), "--weights", champion, "--project", str(RUNS), "--name", name,
     "--exist-ok", "--device", a.device, "--patience", "30")
candidate = str(RUNS / name / "weights/best.pt")

# 3. Compare old and new on the same held-out photos.
scores = {"old_original": evaluate(champion, orig_val_yaml), "new_original": evaluate(candidate, orig_val_yaml)}
if has_new_val:
    scores["old_new_faces"] = evaluate(champion, new_val_yaml)
    scores["new_new_faces"] = evaluate(candidate, new_val_yaml)
ok = scores["new_original"] >= scores["old_original"] - a.tolerance
if has_new_val:
    ok = ok and scores["new_new_faces"] >= scores["old_new_faces"]
print("Scores (mAP50-95):", json.dumps({k: round(v, 3) for k, v in scores.items()}))

record = {"run": name, "approved_total": n, "scores": scores, "promoted": ok, "at": time.time()}
state["history"].append(record)
if ok:
    # 4. Promote: export to ONNX for the website, keep the old one in models_archive/.
    yolo("export.py", "--weights", candidate, "--include", "onnx", "--imgsz", str(a.imgsz), "--opset", "17")
    onnx_out = Path(candidate).with_suffix(".onnx")
    import onnx
    model = onnx.load(str(onnx_out))  # merge any external-data file into one .onnx
    archive = HERE / "models_archive"
    archive.mkdir(parents=True, exist_ok=True)
    live = HERE.parent / "docs/model/best.onnx"
    if live.exists():
        shutil.copy(live, archive / f"best-before-{name}.onnx")
    onnx.save_model(model, str(live), save_as_external_data=False)
    state.update(champion=candidate, trained_on=n)
    print(f"Promoted {name}. docs/model/best.onnx is updated (old one kept in app/models_archive/).")
    print("Next: commit and push docs/model/best.onnx so the website uses it (GITHUB_GUIDE.md, step 6).")
else:
    print("New model was not better on held-out photos, so the live model is unchanged.")
STATE_FILE.write_text(json.dumps(state, indent=1))
