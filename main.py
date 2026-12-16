"""Run the full experiment: train the SVM and the U-Net, compare all four methods, save results and figures.

Usage:
    python main.py --images data/2d_images --masks data/2d_masks --out outputs
"""

import argparse
import csv
import glob
import json
import os
import time

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu
from skimage.segmentation import clear_border

from preprocessing import preprocess, preprocess_mask
from features import extract, FEATURE_NAMES
from models import otsu_predict, kmeans_predict, SVMPixelClassifier
from unet import UNetSegmenter
from postprocessing import postprocess
from evaluate import metrics, summarise

METHODS = ["Otsu", "k-means", "SVM", "U-Net"]


def load_dataset(img_dir, mask_dir):
    """Load every CT slice that has a matching mask, already pre-processed."""
    items = []
    for f in sorted(glob.glob(os.path.join(img_dir, "*.tif"))):
        name = os.path.basename(f)
        m = os.path.join(mask_dir, name)
        if not os.path.exists(m):
            continue
        hu = np.array(Image.open(f))
        img = preprocess(hu)
        items.append(dict(name=name[:7], img=img, feats=extract(img),
                          gt=preprocess_mask(np.array(Image.open(m)))))
    return items


def split(items, seed, train=0.6, val=0.2):
    """Random 60 / 20 / 20 split into training, validation and test sets."""
    idx = np.random.default_rng(seed).permutation(len(items))
    a, b = int(train * len(items)), int((train + val) * len(items))
    pick = lambda ids: [items[i] for i in sorted(ids)]
    return pick(idx[:a]), pick(idx[a:b]), pick(idx[b:])


def body_region(img):
    """Everything except the air outside the patient (used only to sample SVM negatives)."""
    air = img < threshold_otsu(img)
    outside = air & ~clear_border(air)
    return ~outside


def predict(method, item, models):
    """Raw (before post-processing) prediction of one method on one slice."""
    if method == "Otsu":
        return otsu_predict(item["img"])
    if method == "k-means":
        return kmeans_predict(item["img"], item["feats"])
    if method == "SVM":
        return models["SVM"].predict(item["img"], item["feats"])
    return models["U-Net"].predict(item["img"])


def run_method(method, items, models):
    """Run one method on a list of slices and score it before and after post-processing."""
    rows, raw_rows, times = [], [], []
    for it in items:
        t0 = time.perf_counter()
        raw = predict(method, it, models)
        final = postprocess(raw)
        times.append(time.perf_counter() - t0)
        raw_rows.append(metrics(clear_border(raw), it["gt"]))   # before cleaning (outside air removed only)
        rows.append(metrics(final, it["gt"]))
        it.setdefault("pred", {})[method] = final
    return rows, raw_rows, float(np.mean(times) * 1000)


def main():
    """Load data, train the SVM and U-Net, evaluate all four methods and save the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/2d_images")
    ap.add_argument("--masks", default="data/2d_masks")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("Loading and pre-processing ...")
    items = load_dataset(args.images, args.masks)
    train, val, test = split(items, args.seed)
    print(f"{len(items)} slices -> train {len(train)}, validation {len(val)}, test {len(test)}")

    # --- choose SVM settings on the validation set ---------------------------------
    print("Tuning SVM on the validation set ...")
    best = None
    for C in (0.1, 1.0, 10.0):
        svm = SVMPixelClassifier(C=C, seed=args.seed).fit(
            [t["feats"] for t in train], [t["gt"] for t in train], [body_region(t["img"]) for t in train])
        score = np.mean([metrics(postprocess(svm.predict(v["img"], v["feats"])), v["gt"])["f1"] for v in val])
        print(f"  C = {C:<5} validation F1-score = {score:.4f}")
        if best is None or score > best[0]:
            best = (score, C, svm)
    _, best_C, svm = best
    svm.save(os.path.join(args.out, "svm_model.joblib"))
    print(f"Chosen C = {best_C} ({svm.n_train_pixels} training pixels, {svm.n_support} support vectors)")

    # --- train the U-Net (validation set used for early stopping) -------------------
    print("Training the U-Net ...")
    t0 = time.perf_counter()
    unet = UNetSegmenter(seed=args.seed).fit([t["img"] for t in train], [t["gt"] for t in train],
                                             [v["img"] for v in val], [v["gt"] for v in val], epochs=60)
    unet_minutes = (time.perf_counter() - t0) / 60
    unet.save(os.path.join(args.out, "unet_model.keras"))
    print(f"U-Net: {unet.n_params:,} parameters, {unet.epochs_run} epochs, {unet_minutes:.1f} min")
    models = {"SVM": svm, "U-Net": unet}

    # --- evaluate the four methods on the test set ----------------------------------
    results, per_image = {}, {}
    for m in METHODS:
        rows, raw_rows, ms = run_method(m, test, models)
        per_image[m] = rows
        results[m] = dict(final=summarise(rows), raw=summarise(raw_rows), ms_per_image=ms)

    # --- print and save --------------------------------------------------------------
    keys = ("accuracy", "precision", "recall", "f1")
    print(f"\nTest set ({len(test)} slices):")
    print(f"{'Method':8s} {'Accuracy':>9s} {'Precision':>10s} {'Recall':>8s} {'F1-score':>9s}")
    for m in METHODS:
        f = results[m]["final"]
        print(f"{m:8s} {f['accuracy'][0]:9.3f} {f['precision'][0]:10.3f} {f['recall'][0]:8.3f} {f['f1'][0]:9.3f}")

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "accuracy", "precision", "recall", "f1_score"])
        for m in METHODS:
            w.writerow([m] + [round(results[m]["final"][k][0], 4) for k in keys])
    json.dump(dict(seed=args.seed, split=dict(train=len(train), val=len(val), test=len(test)),
                   svm=dict(C=best_C, train_pixels=svm.n_train_pixels, support_vectors=svm.n_support),
                   unet=dict(parameters=unet.n_params, epochs=unet.epochs_run, train_minutes=round(unet_minutes, 2)),
                   results=results, test_ids=[t["name"] for t in test],
                   per_image={m: [r["f1"] for r in per_image[m]] for m in METHODS}),
              open(os.path.join(args.out, "results.json"), "w"), indent=1)

    save_figures(test, per_image, args.out)
    print(f"\nSaved results, model and figures in '{args.out}/'")


def overlay(img, pred, gt):
    """Green = correct lung, red = false positive, blue = missed lung."""
    rgb = np.stack([img] * 3, -1).astype(np.float32) / 255
    rgb[pred & gt] = rgb[pred & gt] * 0.4 + np.array([0.2, 0.8, 0.2]) * 0.6
    rgb[pred & ~gt] = [1.0, 0.25, 0.25]
    rgb[~pred & gt] = [0.2, 0.45, 1.0]
    return rgb


def save_figures(test, per_image, out):
    """Save the feature maps, the method comparison and the F1-score box plot."""
    # 1) the three features on one slice
    it = test[0]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    ax[0].imshow(it["img"], cmap="gray"); ax[0].set_title("Pre-processed slice")
    for i, name in enumerate(FEATURE_NAMES):
        ax[i + 1].imshow(it["feats"][..., i], cmap="magma"); ax[i + 1].set_title(name)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(out, "features.png"), dpi=150, bbox_inches="tight"); plt.close()

    # 2) the four methods on a typical slice and on the two hardest slices
    order = np.argsort([r["f1"] for r in per_image["Otsu"]])
    picks = [int(order[len(test) // 2]), int(order[1]), int(order[0])]   # a typical slice + the two hardest for Otsu
    fig, ax = plt.subplots(len(picks), len(METHODS), figsize=(3.4 * len(METHODS), 3.5 * len(picks)))
    for r, i in enumerate(picks):
        for c, m in enumerate(METHODS):
            ax[r, c].imshow(overlay(test[i]["img"], test[i]["pred"][m], test[i]["gt"]))
            ax[r, c].set_title(f"{m} | {test[i]['name']} | F1 {per_image[m][i]['f1']:.3f}", fontsize=9)
            ax[r, c].axis("off")
    fig.text(0.5, 0.005, "Green = correct lung   Red = false positive   Blue = missed lung", ha="center", fontsize=9)
    plt.tight_layout(rect=(0, 0.02, 1, 1)); plt.savefig(os.path.join(out, "comparison.png"), dpi=130); plt.close()

    # 3) F1-score distribution per method
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.boxplot([[r["f1"] for r in per_image[m]] for m in METHODS])
    ax.set_xticks(range(1, len(METHODS) + 1)); ax.set_xticklabels(METHODS)
    ax.set_ylabel("F1-score (test slices)"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(out, "f1_boxplot.png"), dpi=150); plt.close()


if __name__ == "__main__":
    main()
