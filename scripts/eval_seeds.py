"""Score every training seed of the test-split U-Nets on the 50 independent lakes (same region as eval_independent.py).

Put the Kaggle files (seed_results.zip contents) in models/, then:  python scripts/eval_seeds.py
Seed 42 is the existing seg_{channels}_test.pt. Missing checkpoints are listed and skipped.
Output: reports/seeds/per_lake.csv, summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt

from eval_independent import BUFFER_M, EVAL, INTERIM, THR, metrics
from src.training.predict_masks import load_model, predict_scene

OUT = ROOT / "reports" / "seeds"


def main():
    lakes = pd.read_csv(ROOT / "configs" / "independent_test_lakes.csv")
    lakes = lakes[lakes.role == "primary"]
    rows = []
    for ch in ("fused", "sar", "optical"):
        for seed in (42, 1, 2):
            f = ROOT / "models" / (f"seg_{ch}_test.pt" if seed == 42 else f"seg_{ch}_test_seed{seed}.pt")
            if not f.exists():
                print("missing", f.name)
                continue
            model = load_model(f)
            for r in lakes.itertuples():
                ed = EVAL / r.lake_id
                with rasterio.open(INTERIM / r.lake_id / "2022" / "stack.tif") as src:
                    stack, px = src.read().astype(np.float32), abs(src.transform.a)
                ref_all, ref = np.load(ed / "ref_all.npy").astype(bool), np.load(ed / "ref_target.npy").astype(bool)
                region = (distance_transform_edt(~ref) * px <= BUFFER_M) & ~(ref_all & ~ref)
                m = metrics(predict_scene(*model, stack)[0] > THR, ref, region)
                rows.append({"channels": ch, "seed": seed, "lake_id": r.lake_id, "iou": m["iou"], "f1": m["f1"]})
            print(f.name, "done", flush=True)
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "per_lake.csv", index=False)
    per_seed = d.groupby(["channels", "seed"])[["iou", "f1"]].mean()
    s = per_seed.groupby("channels").agg(["mean", "std", "count"])
    s.to_csv(OUT / "summary.csv")
    print(per_seed.round(4).to_string(), "\n\nacross seeds\n", s.round(4).to_string())


if __name__ == "__main__":
    main()
