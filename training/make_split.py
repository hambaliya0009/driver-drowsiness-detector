"""Build an honest train/validation split of the awake/drowsy photos.

Reads  data/images + data/labels   (original files, never modified)
Writes data_split/images/{train,val} + data_split/labels/{train,val}
       with class ids remapped from the old 17-class list
       (15 = awake, 16 = drowsy) to the clean 2-class list (0 = awake, 1 = drowsy).

How the split is chosen
- The photos come from two capture sessions: a webcam burst (uuid1 names
  containing "fa9a", one photo every 2 s) and a Pixel 7 phone session.
- Neighbouring frames in a burst are near-duplicates, so a random split would
  leak almost-identical photos into validation and inflate the score again.
- For each (session, class) we therefore sort by capture time and hold out the
  LAST ~20% as one contiguous block. Validation photos were never seen nearby
  in time during training.
- Photos without a label file are skipped and reported.

Run from the "FinalProject Folder":  python make_split.py
"""
import os
import shutil
import uuid

from PIL import Image

SRC_IMG = os.path.join("data", "images")
SRC_LBL = os.path.join("data", "labels")
DST = "data_split"
OLD_TO_NEW = {"15": "0", "16": "1"}  # awake, drowsy
VAL_FRACTION = 0.2


def capture_time(fname):
    path = os.path.join(SRC_IMG, fname)
    stem = fname.split(".")[1]
    if "fa9a" in stem:  # uuid1 carries its creation timestamp
        return ("webcam", uuid.UUID(stem).time)
    exif = Image.open(path).getexif()
    return ("phone", exif.get(306) or os.path.getmtime(path))


def main():
    groups, unlabelled = {}, []
    for f in sorted(os.listdir(SRC_IMG)):
        if not f.lower().endswith(".jpg"):
            continue
        cls = f.split(".")[0]
        if not os.path.exists(os.path.join(SRC_LBL, f[:-4] + ".txt")):
            unlabelled.append(f)
            continue
        session, t = capture_time(f)
        groups.setdefault((session, cls), []).append((t, f))

    for split in ("train", "val"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(DST, kind, split), exist_ok=True)

    counts = {}
    for (session, cls), items in sorted(groups.items()):
        items.sort()
        n_val = max(1, round(len(items) * VAL_FRACTION))
        for i, (_, f) in enumerate(items):
            split = "val" if i >= len(items) - n_val else "train"
            counts[(split, cls)] = counts.get((split, cls), 0) + 1
            shutil.copy2(os.path.join(SRC_IMG, f), os.path.join(DST, "images", split, f))
            with open(os.path.join(SRC_LBL, f[:-4] + ".txt")) as src:
                lines = []
                for line in src:
                    parts = line.split()
                    if not parts:
                        continue
                    parts[0] = OLD_TO_NEW[parts[0]]
                    lines.append(" ".join(parts))
            with open(os.path.join(DST, "labels", split, f[:-4] + ".txt"), "w") as dst:
                dst.write("\n".join(lines) + "\n")
        print(f"{session:6s} {cls:6s}: {len(items) - n_val} train, {n_val} val")

    with open(os.path.join(DST, "classes.txt"), "w") as fh:
        fh.write("awake\ndrowsy\n")
    print("totals:", {f"{s}/{c}": n for (s, c), n in sorted(counts.items())})
    if unlabelled:
        print("skipped (no label file):", ", ".join(unlabelled))


if __name__ == "__main__":
    main()
