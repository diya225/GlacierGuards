"""Cloud stress test on the 50 independent lakes. Rules: docs/CLOUD_TEST.md.

    python scripts/cloud_stress_test.py                 # all lakes that have a stack and reference
Output: reports/cloud_test/per_lake.csv, summary.csv, summary.txt, cloud_test.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import joblib
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.stats import wilcoxon

from eval_independent import BUFFER_M, CKPT, EVAL, INTERIM, THR, metrics
from src.training.predict_masks import load_model, predict_scene
from src.training.seg_dataset import NODATA, OPTICAL_IDX, normalize

OUT = ROOT / "reports" / "cloud_test"
FRACTIONS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.00)
REPS, SIGMA_PX, MIN_OPTICAL = 3, 15, 0.8


def cloud_mask(shape, f, seed):
    if f <= 0:
        return np.zeros(shape, bool)
    if f >= 1:
        return np.ones(shape, bool)
    field = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), SIGMA_PX)
    return field >= np.quantile(field, 1 - f)


def rf_predict(model, x):
    return model.predict_proba(x.reshape(10, -1).T)[:, 1].reshape(x.shape[1:]) > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="+")
    ap.add_argument("--max-minutes", type=float, default=1e9, help="stop cleanly after this long; rerun to resume")
    ap.add_argument("--jobs", type=int, default=4, help="CPU cores for the forests")
    a = ap.parse_args()
    start = time.time()
    lakes = pd.read_csv(ROOT / "configs" / "independent_test_lakes.csv")
    lakes = lakes[lakes.lake_id.isin(a.lakes)] if a.lakes else lakes[lakes.role == "primary"]
    unet = load_model(CKPT)
    abl = {tag: load_model(ROOT / "models" / f"seg_{n}_test.pt") for tag, n in (("unet_optical_only", "optical"), ("unet_sar_only", "sar"))
           if (ROOT / "models" / f"seg_{n}_test.pt").exists()}
    rf = joblib.load(ROOT / "models" / "rf_baseline.joblib")["model"]
    rf_st = joblib.load(ROOT / "models" / "rf_sar_terrain.joblib")["model"]
    rf.n_jobs = rf_st.n_jobs = a.jobs
    base = ["unet_fused", "rf", "rf_fair", "unet_fused_partial", "ndwi_0.3", "sar_-15dB"]
    rows, missing, have = [], [], {}
    saved = OUT / "per_lake.csv"
    if saved.exists():  # resume: keep only complete (lake, model) sets; masks are seeded, so adding models later is exact
        old = pd.read_csv(saved).dropna()
        full = (len(FRACTIONS) - 2) * REPS + 2
        n = old.groupby(["lake_id", "model"]).size()
        old = old[pd.MultiIndex.from_frame(old[["lake_id", "model"]]).isin(n[n == full].index)]
        rows = old.to_dict("records")
        have = old.groupby("lake_id").model.apply(set).to_dict()
        print(f"resuming: saved results for {len(have)} lakes", flush=True)
    stopped = False
    for r in lakes.itertuples():
        todo = set(base) | set(abl)
        todo -= have.get(r.lake_id, set())
        if not todo:
            continue
        run_base = bool(todo & set(base))  # skip the slow forests when only the ablation models are missing
        if run_base:
            rows = [x for x in rows if x["lake_id"] != r.lake_id]
        if time.time() - start > 60 * a.max_minutes:
            stopped = True
            break
        sp, ed = INTERIM / r.lake_id / "2022" / "stack.tif", EVAL / r.lake_id
        if not sp.exists() or not (ed / "ref_target.npy").exists():
            missing.append(r.lake_id)
            continue
        with rasterio.open(sp) as src:
            clear = src.read().astype(np.float32)
            px = abs(src.transform.a)
        ref_all, ref = np.load(ed / "ref_all.npy").astype(bool), np.load(ed / "ref_target.npy").astype(bool)
        region = (distance_transform_edt(~ref) * px <= BUFFER_M) & ~(ref_all & ~ref)
        cache = {}  # predictions that do not depend on the mask once optical data are dropped
        for f in FRACTIONS:
            for rep in range(REPS if 0 < f < 1 else 1):
                cloud = cloud_mask(ref.shape, f, 1000 * int(r.tp_id) + rep)
                stack = clear.copy()
                for i in OPTICAL_IDX:
                    stack[i][cloud] = NODATA
                valid = np.isfinite(stack) & (stack != NODATA)
                cov = float(valid[2:7].all(0).mean())
                dropped = cov < MIN_OPTICAL
                if run_base and dropped and "unet" not in cache:
                    x = normalize(stack, valid)
                    x[OPTICAL_IDX] = 0
                    cache["unet"] = predict_scene(*unet, stack)[0] > THR
                    cache["rf"] = rf_predict(rf, x)
                    cache["rf_sar_terrain"] = rf_predict(rf_st, x)
                preds = {}
                if run_base:
                    if dropped:
                        preds["unet_fused"], preds["rf"], preds["rf_fair"] = cache["unet"], cache["rf"], cache["rf_sar_terrain"]
                    else:
                        preds["unet_fused"] = predict_scene(*unet, stack)[0] > THR
                        preds["rf"] = preds["rf_fair"] = rf_predict(rf, normalize(stack, valid))
                    preds["unet_fused_partial"] = predict_scene(*unet, stack, min_optical=0.0)[0] > THR
                    preds["ndwi_0.3"] = valid[3] & (stack[3] > 0.3)
                    preds["sar_-15dB"] = valid[0] & (stack[0] < -15.0)
                for tag, am in abl.items():
                    if tag == "unet_sar_only":  # radar input does not change with cloud: predict once per lake
                        if tag not in cache:
                            cache[tag] = predict_scene(*am, stack, min_optical=0.0)[0] > THR
                        preds[tag] = cache[tag]
                    else:
                        preds[tag] = predict_scene(*am, stack, min_optical=0.0)[0] > THR
                for name, p in preds.items():
                    rows.append({"lake_id": r.lake_id, "size_class": r.size_class, "cloud": f, "rep": rep, "model": name,
                                 "optical_valid_fraction": round(cov, 4), "iou": metrics(p, ref, region)["iou"]})
        print(r.lake_id, "done", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "per_lake.csv", index=False)
    if missing:
        print("NOT SCORED:", missing)
    if stopped:
        sys.exit(f"time limit reached with {pd.DataFrame(rows).lake_id.nunique()} lakes scored; rerun to resume")
    summarise(pd.DataFrame(rows))


def holm(p):
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.asarray(p)[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def summarise(d):
    t = d.groupby(["model", "cloud", "lake_id"]).iou.mean()
    wide = t.unstack("lake_id")
    rng = np.random.default_rng(0)
    rows = []
    for model in wide.index.get_level_values(0).unique():
        for f in FRACTIONS:
            v = wide.loc[(model, f)].to_numpy()
            boot = rng.choice(v, (10000, len(v))).mean(1)
            rows.append({"model": model, "cloud": f, "n": len(v), "mean_iou": v.mean(), "lo": np.quantile(boot, .025),
                         "hi": np.quantile(boot, .975), "median_iou": np.median(v)})
    s = pd.DataFrame(rows)
    s["fused_minus_model"], s["p_holm"] = np.nan, np.nan
    verdict = []
    for model in s.model.unique():
        if model == "unet_fused":
            continue
        diffs = [wide.loc[("unet_fused", f)] - wide.loc[(model, f)] for f in FRACTIONS[1:]]
        p = [wilcoxon(x).pvalue if np.any(x != 0) else 1.0 for x in diffs]
        for f, x, q in zip(FRACTIONS[1:], diffs, holm(p)):
            m = (s.model == model) & (s.cloud == f)
            s.loc[m, "fused_minus_model"], s.loc[m, "p_holm"] = x.mean(), q
        x = s[(s.model == model) & (s.cloud >= 0.25)]
        shown = bool(((x.fused_minus_model > 0) & (x.p_holm < 0.05)).all())
        verdict.append(f"fused U-Net vs {model}: benefit under cloud {'SHOWN' if shown else 'not shown'}")
    s.to_csv(OUT / "summary.csv", index=False)
    text = s.pivot(index="model", columns="cloud", values="mean_iou").round(3).to_string() + "\n\n" + "\n".join(verdict)
    base = ROOT / "reports" / "independent_eval" / "per_lake.csv"
    b = pd.read_csv(base).set_index(["model", "lake_id"]).iou_target
    for mine, theirs in (("unet_fused", "unet"), ("rf", "rf_0.5"), ("ndwi_0.3", "ndwi_0.3"), ("sar_-15dB", "sar_-15dB"),
                         ("unet_optical_only", "unet_optical_only"), ("unet_sar_only", "unet_sar_only")):
        if mine not in wide.index.get_level_values(0):
            continue
        x = wide.loc[(mine, 0.0)]
        text += f"\ncheck f=0 {mine}: max difference from the independent test {np.abs(x - b.loc[theirs].reindex(x.index)).max():.4f}"
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, x in s.groupby("model"):
        ax.errorbar(100 * x.cloud, x.mean_iou, yerr=[x.mean_iou - x.lo, x.hi - x.mean_iou], marker="o", capsize=2, label=model)
    ax.set_xlabel("simulated cloud cover of the optical image (%)")
    ax.set_ylabel("mean target-lake IoU (50 lakes, 95% CI)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cloud_test.png", dpi=140)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
