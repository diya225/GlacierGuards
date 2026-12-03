"""Evaluator figure: U-Net prediction vs manual Third Pole 2022 outline for unseen lakes (data/eval + data/interim).
Rows = lakes; columns = input (NDWI), manual reference, model prediction, overlay (blue hit, red false positive, yellow missed).
Lakes are fixed in advance (lowest, middle, highest IoU of the 6 local lakes), not picked by eye."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, rasterio

R = Path(__file__).resolve().parents[1]
LAKES = ["TP_3866", "TP_3630", "TP_4069"]
OUT = R / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
pl = pd.read_csv(R / "reports" / "independent_eval" / "per_lake.csv")
pl = pl[pl.model == "unet"].set_index("lake_id")

fig, ax = plt.subplots(len(LAKES), 4, figsize=(13, 3.4 * len(LAKES)))
for i, lk in enumerate(LAKES):
    ed = R / "data" / "eval" / lk
    pred = np.load(ed / "pred_unet.npy").astype(np.float32) > 0.5
    ref = np.load(ed / "ref_target.npy") > 0
    refall = np.load(ed / "ref_all.npy") > 0
    with rasterio.open(R / "data" / "interim" / lk / "2022" / "stack.tif") as s:
        ndwi = s.read(4)
    ys, xs = np.where(ref)
    pad = 40
    sl = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    base = np.where(ndwi > -9000, np.clip((ndwi + 1) / 2, 0, 1), 0.3)[sl]
    rgb = np.dstack([base] * 3)
    err = rgb.copy()
    p, r, ra = pred[sl], ref[sl], refall[sl]
    err[p & ~ra] = [1, .2, .2]
    err[~p & r] = [1, 1, 0]
    err[p & ra] = [0, .6, 1]
    cols = [(rgb, "Sentinel-2 NDWI (input)"), (rgb, "Manual reference outline"), (rgb, "U-Net prediction"), (err, "Overlay")]
    for j, (im, t) in enumerate(cols):
        a = ax[i, j]
        a.imshow(im)
        if j == 1:
            a.contour(r, [.5], colors="red", linewidths=1.4)
        if j == 2:
            a.contour(p, [.5], colors="cyan", linewidths=1.4)
        if j == 3:
            a.contour(r, [.5], colors="white", linewidths=.6)
        a.set_xticks([]); a.set_yticks([])
        if i == 0:
            a.set_title(t, fontsize=10)
    row = pl.loc[lk]
    ax[i, 0].set_ylabel(f"{lk}\nIoU {row.iou_target:.2f}\narea {row.area_ref_km2:.2f} km2", fontsize=9)
fig.suptitle("Unseen lakes (never in training): U-Net vs manual Third Pole 2022 outline. Overlay: blue = agree, red = model only, yellow = missed",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "pred_vs_reference_unseen_lakes.png", dpi=130)
print("wrote", OUT / "pred_vs_reference_unseen_lakes.png")
