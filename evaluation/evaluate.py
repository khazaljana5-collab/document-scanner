"""Test our scanner and the original repo on 100 tilted photos of 20 Kaggle receipts.

Usage (from the project root):
    python evaluation/evaluate.py --kaggle data/kaggle

For each receipt in evaluation/kaggle_receipts.txt we make 5 tilted photos
(seeds 8000-8099) with make_test_photos.py, so we know the real corners.
A detection is "correct" if its IoU with the real page is at least 0.9.
The results table and the report figures are saved in results/.

References: original_repo() copies the detector of jo-he-cityzen/document-scanner
(https://github.com/jo-he-cityzen/document-scanner) to compare with it.
IoU with cv2.intersectConvexConvex (OpenCV documentation).
Parts of this code were written with help from Claude (Anthropic AI assistant).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main as scanner                                   # noqa: E402
from evaluation.make_test_photos import make_sample      # noqa: E402

FIRST_SEED, PER_RECEIPT = 8000, 5
DESKS = [("plain_dark", "Plain dark desk"), ("wood", "Wood desk"),
         ("light_low_contrast", "Light desk, low contrast"), ("cluttered", "Cluttered desk")]


def original_repo(img):
    """The detector of the original main.py (jo-he-cityzen), unchanged:
    resize to 960 x 1280, Canny(190, 190), biggest contour with 4 points."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (960, 1280))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    canny = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 190, 190)
    contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    biggest, max_area = [], 0
    for c in contours:
        area = cv2.contourArea(c)
        if area > 500:
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if area > max_area and len(approx) == 4:
                biggest, max_area = approx, area
    if len(biggest) == 0:
        return None
    corners = scanner.order_corners(biggest)
    corners[:, 0] *= w / 960
    corners[:, 1] *= h / 1280
    return corners


def ours(img):
    return scanner.detect(img)


def iou(a, b):
    a = cv2.convexHull(np.float32(a).reshape(-1, 1, 2))
    b = cv2.convexHull(np.float32(b).reshape(-1, 1, 2))
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / (cv2.contourArea(a) + cv2.contourArea(b) - inter + 1e-9)


def judge(corners, truth):
    if corners is None:
        return "not found"
    return "correct" if iou(corners[[0, 1, 3, 2]], truth) >= 0.9 else "wrong crop"


def rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", required=True, help="folder with the Kaggle receipt images")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    names = (ROOT / "evaluation" / "kaggle_receipts.txt").read_text().split()
    pages = [cv2.imread(str(Path(args.kaggle) / n)) for n in names]
    if any(p is None for p in pages):
        sys.exit("Some Kaggle images are missing - check the --kaggle folder.")
    pages = [p.astype(np.float32) for p in pages]
    photo = lambda seed: make_sample(seed, page=pages[(seed - FIRST_SEED) // PER_RECEIPT])

    rows = []
    for seed in range(FIRST_SEED, FIRST_SEED + len(pages) * PER_RECEIPT):
        img, _, meta = photo(seed)
        rows.append({"seed": seed, "desk": meta.background, "shadow": meta.shadow, "finger": meta.occlusion,
                     "original": judge(original_repo(img), meta.corners), "ours": judge(ours(img), meta.corners)})

    def line(label, subset):
        n = len(subset)
        o = sum(r["original"] == "correct" for r in subset)
        u = sum(r["ours"] == "correct" for r in subset)
        return f"| {label} | {n} | {o} ({100 * o / n:.0f} %) | {u} ({100 * u / n:.0f} %) |"

    table = ["| Condition | Photos | Original repo correct | Ours correct |", "| --- | --- | --- | --- |"]
    table += [line(label, [r for r in rows if r["desk"] == key]) for key, label in DESKS]
    table.append(line("With a shadow", [r for r in rows if r["shadow"]]))
    table.append(line("Finger on the edge", [r for r in rows if r["finger"]]))
    table.append(line("**All photos**", rows))
    counts = {k: Counter(r[k] for r in rows) for k in ("original", "ours")}
    summary = "\n".join(table) + "\n\n" + "\n".join(
        f"{k}: {dict(c)}" for k, c in counts.items()) + "\n"
    (out / "summary.md").write_text(summary)
    with open(out / "per_photo.csv", "w") as f:
        f.write("seed,desk,shadow,finger,original,ours\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ("seed", "desk", "shadow", "finger", "original", "ours")) + "\n")
    print(summary)

    # Figure 1: every step on one photo
    img, _, _ = photo(8001)
    gray, blurred, canny, closed = scanner.preprocess(img)
    corners, page, bw = scanner.scan(img)
    steps = [("1. Input", img), ("2. Gray + blur", blurred), ("3. Canny", canny), ("4. Dilate + erode", closed),
             ("5. Corners", scanner.draw_corners(img, corners)), ("6. Corrected", page), ("7. Black & white", bw)]
    fig, ax = plt.subplots(1, 7, figsize=(21, 5))
    for a, (t, im) in zip(ax, steps):
        a.imshow(rgb(im), cmap="gray"); a.set_title(t, fontsize=14); a.axis("off")
    plt.tight_layout(); plt.savefig(out / "fig_pipeline.png", dpi=110); plt.close()

    # Figure 2: original repo vs ours on photos where the original fails
    picks = ([r["seed"] for r in rows if r["original"] == "wrong crop" and r["ours"] == "correct"][:2]
             + [r["seed"] for r in rows if r["original"] == "not found" and r["ours"] == "correct"][:1])
    fig, ax = plt.subplots(2, 3, figsize=(14, 10))
    for i, seed in enumerate(picks):
        img, _, _ = photo(seed)
        c, page, bw = scanner.scan(img)
        both = scanner.draw_corners(img, c)
        oc = original_repo(img)
        if oc is not None:
            cv2.polylines(both, [oc[[0, 1, 3, 2]].astype(int).reshape(-1, 1, 2)], True, (0, 140, 255), 6)
        ax[0, i].imshow(rgb(both)); ax[0, i].set_title("Original: " + ("wrong crop (orange)" if oc is not None else "no page found") + ", ours: green", fontsize=12)
        ax[1, i].imshow(bw, cmap="gray"); ax[1, i].set_title("Our black-and-white scan", fontsize=12)
        ax[0, i].axis("off"); ax[1, i].axis("off")
    plt.tight_layout(); plt.savefig(out / "fig_compare.png", dpi=100); plt.close()

    # Figure 3: our failures with their edge images
    fails = [r for r in rows if r["ours"] != "correct"]
    picks = []
    labels = []
    for key, label in (("cluttered", "Cluttered desk"), ("light_low_contrast", "Light desk")):
        picks += [r["seed"] for r in fails if r["desk"] == key][:1]; labels.append(label)
    picks += [r["seed"] for r in fails if r["finger"]][:1]; labels.append("Finger on the edge")
    fig, ax = plt.subplots(2, len(picks), figsize=(14, 10))
    for i, seed in enumerate(picks):
        img, _, meta = photo(seed)
        ax[0, i].imshow(rgb(img)); ax[0, i].set_title(labels[i] + ": no page found", fontsize=12)
        small = cv2.resize(img, None, fx=scanner.WORK_HEIGHT / img.shape[0], fy=scanner.WORK_HEIGHT / img.shape[0])
        ax[1, i].imshow(scanner.preprocess(small)[3], cmap="gray"); ax[1, i].set_title("Edges after dilate + erode", fontsize=12)
        ax[0, i].axis("off"); ax[1, i].axis("off")
    plt.tight_layout(); plt.savefig(out / "fig_fail.png", dpi=100); plt.close()
    # Figure 4: the two real phone photos in input_images/
    fig, ax = plt.subplots(2, 3, figsize=(14, 10))
    for i, name in enumerate(["real_photo1.jpg", "real_photo2.jpg"]):
        img = cv2.imread(str(ROOT / "input_images" / name))
        c, page, bw = scanner.scan(img)
        for a, (t, im) in zip(ax[i], [("Real photo: detected page", scanner.draw_corners(img, c)),
                                      ("Corrected (colour)", page), ("Black & white", bw)]):
            a.imshow(rgb(im), cmap="gray"); a.set_title(t, fontsize=12); a.axis("off")
    plt.tight_layout(); plt.savefig(out / "fig_real.png", dpi=90); plt.close()
    print("Saved results in", out)


if __name__ == "__main__":
    main()
