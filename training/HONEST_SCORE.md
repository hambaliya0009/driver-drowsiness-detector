# Getting an honest accuracy score for the awake/drowsy detector

## What was wrong

`yolov5/dataset.yml` pointed `train:` and `val:` at the same `images` folder, so
every "validation" photo had also been trained on. That is why the earlier runs
(for example `runs/train/exp11`, 150 epochs) report mAP50 ≈ 0.995: the model was
being tested on photos it had memorised. It also listed 17 classes, 15 of them
left over from the tutorial (dog, meatballs, cavity...), and the labels used
ids 15 (awake) and 16 (drowsy).

Nothing in the original files was changed. Everything below is new, next to them.

## Result (retrained 30 Nov 2026, run `yolov5/runs/train/honest_split`)

Same settings as `exp11` (yolov5s, img 320, batch 16, 150 epochs), trained on
the 62 training photos only and scored on the 16 held-out photos:

| Class | Images | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 16 | 0.993 | 1.000 | 0.995 | 0.963 |
| awake | 8 | 0.993 | 1.000 | 0.995 | 0.975 |
| drowsy | 8 | 0.992 | 1.000 | 0.995 | 0.951 |

All 16 held-out photos were classified correctly. The two unlabelled photos
were also predicted correctly (awake, drowsy), including `awake.eef0199c`
from the next day.

**What this means:** on photos it has never seen, from the same person and
setting, the detector really does tell awake from drowsy. The old 0.995 was
inflated in principle, but the model happens to be this good on this data.
With only 16 test photos, one mistake would cost about 6 points, so treat it as
"no errors in 16" rather than "99.5% accurate". It does **not** yet say anything
about other people, a car cabin, night driving, or glasses; see the caveat at
the end.

## New files

| File | What it is |
|---|---|
| `make_split.py` | Builds the split from `data/images` + `data/labels` (read only). |
| `data_split/` | Its output: `images/train`, `images/val`, `labels/train`, `labels/val`, with labels remapped to 0 = awake, 1 = drowsy. |
| `yolov5/dataset_split.yml` | Clean config: two classes, separate train and val folders. |
| `yolov5/runs/train/honest_split/` | The retrained run: `weights/best.pt`, `confusion_matrix.png`, `results.csv`. |

## How the split was chosen

80 photos, 78 labelled (40 awake, 38 drowsy), from two capture sessions:

* **Webcam burst** (file names containing `fa9a`): 20 awake + 20 drowsy, one frame every 2 seconds.
* **Pixel 7 phone photos**: 20 awake + 18 drowsy labelled, taken in quick bursts on 14 Apr 2024.

Neighbouring frames in a burst are almost identical. A random split would put
near-copies of training photos into validation and inflate the score again, so
for each session and class the photos are sorted by capture time and the **last
~20% form one held-out block**:

| | train | val |
|---|---|---|
| webcam awake | 16 | 4 |
| webcam drowsy | 16 | 4 |
| phone awake | 16 | 4 |
| phone drowsy | 14 | 4 |
| **total** | **62** | **16** |

### Two unlabelled photos

These have no `.txt` label, so YOLOv5 treated them as "nothing here" backgrounds
before, and the split script skips them:

* `awake.eef0199c-6ded-4224-b042-92cf2aca41c7.jpg`: taken on **15 Apr 2024**, a day after everything else. Worth labelling in labelImg; it is the only photo from a different session, so it makes a good extra test image.
* `drowsy.fd37d136-6ed6-4cad-b2c2-6b8ae9cccafd.jpg`: from the 14 Apr phone session.

After labelling, rerun `python make_split.py` (it rebuilds `data_split/`).

## How to retrain

From the `yolov5` folder (same command as the notebook, just the new config):

```bash
python train.py --img 320 --batch 16 --epochs 150 --data dataset_split.yml --weights yolov5s.pt --name honest_split
```

Then point the notebook's custom-model cell at the new weights:

```python
model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/honest_split/weights/best.pt')
```

Class names still come out as `awake` / `drowsy`, so the rest of the notebook works unchanged.

To re-score saved weights on the held-out photos only:

```bash
python val.py --data dataset_split.yml --weights runs/train/honest_split/weights/best.pt --img 320 --task val
```

**If you use a newer Python / PyTorch / NumPy than the notebook's Colab setup**
(torch ≥ 2.6, NumPy 2), this older YOLOv5 copy needs three small workarounds:
`export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` before running, `pip install "setuptools<81"`,
and replacing `np.trapz(` with `np.trapezoid(` in `utils/metrics.py`.

## How to read the score

`val.py` (and the end of `train.py`) prints one row for `all` and one per class:

* **P (precision)**: of the boxes the model called "drowsy", how many really were drowsy. Low precision = false alarms.
* **R (recall)**: of the truly drowsy faces, how many it caught. For a safety alert this matters most: low recall = missed drowsiness.
* **mAP50**: overall detection quality when a box counts as correct if it overlaps the true box by ≥ 50%. The headline number.
* **mAP50-95**: the same, averaged over stricter overlap levels. Mostly about how tight the boxes are, which matters less here than getting the class right.

Also open `runs/train/honest_split/confusion_matrix.png`: the awake↔drowsy cells
show exactly which mistakes it makes.

## Caveat: still optimistic

All photos are of one person, in one room, over a few minutes. Holding out the
last block of each burst removes the near-duplicate leak, but the validation
photos still share the same face, lighting and background. The truest test is a
**fresh recording** in a different place, ideally in a car: a different day,
lighting, glasses or no glasses, and other people. Put those in a
`data_test/images` + `data_test/labels` folder and add `test: ...` to the config,
then run `val.py --task test`.
