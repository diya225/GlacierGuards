# Repeated training seeds (2026-12-06)

Same recipe, three seeds (42 = the original models, 1 and 2 = `kaggle/kaggle_seeds.ipynb`), `--split test`, scored on the 50 independent lakes (`scripts/eval_seeds.py`, `reports/seeds/`). Best epoch is chosen on the 6 test lakes, not on the 50.

| Mean target IoU, 50 lakes | seed 42 | seed 1 | seed 2 | mean | sd |
|---|---|---|---|---|---|
| Fused | 0.843 | 0.827 | 0.826 | **0.832** | 0.010 |
| Optical-only | 0.786 | 0.794 | 0.781 | 0.787 | 0.007 |
| Radar-only | 0.752 | 0.737 | 0.757 | 0.749 | 0.010 |

- Seed 42 was the highest fused run. Report the three-seed mean (0.832, bootstrap 95% CI about 0.78 to 0.88 over lakes), not 0.843.
- Fused beat radar-only on every seed (p <= 0.0001, 42 of 50 lakes on the seed average).
- Fused beat optical-only on average in every seed but not significantly in any (seed-average gap +0.046, p = 0.40, 25 of 50 lakes).
- Per-lake fused IoU varied between seeds by a median of 0.016, but up to 0.46 on a few lakes; scores for single small lakes are not reliable.
- 6-test-lake IoU: fused 0.917 to 0.923, optical-only 0.925 to 0.929, radar-only 0.831 to 0.841.
- Three seeds are enough to show the spread, not to estimate it precisely.
