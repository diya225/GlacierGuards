# Cloud stress test

## Rules (written 2026-12-03, before any cloud result was computed)
**Question:** when part of the optical image is missing, does the fused U-Net stay more accurate than the alternatives?

- Lakes and reference: the 50 independent lakes, Third Pole 2022 manual polygons, same target-lake IoU region as `eval_independent.py`.
- Cloud simulation: a smooth random field (Gaussian filter, 150 m) over each window; the highest fraction f is marked cloudy and all five optical channels are set to no-data there. f = 0, 0.10, 0.25, 0.50, 0.75, 1.00; 3 masks per lake and f (seed = 1000 x inventory id + replicate), the lake's IoU is the mean of the 3. Radar and terrain are unchanged.
- Limits of the simulation: perfect cloud detection, no bright cloud pixels, no shadows. It is not real cloud.
- Methods:
  1. U-Net fused, operational rule (optical channels dropped for the whole window when less than 80% is valid). **Primary.**
  2. U-Net fused keeping the partial optical data (rule switched off). Secondary.
  3. Random forest, operational rule (existing model).
  4. Random forest trained on radar and terrain only (`models/rf_sar_terrain.joblib`, same sampling and lakes), used when optical is below 80% valid; the existing forest otherwise. This is the fair forest comparator.
  5. NDWI > 0.3 (cloudy pixels counted as not water).
  6. VV < -15 dB.
  7. Optical-only U-Net (partial optical kept) and 8. radar-only U-Net, when the `--split test` ablation checkpoints are available. Added later with the same masks.
- Statistics: mean IoU over 50 lakes with bootstrap 95% CI; paired Wilcoxon of method 1 against each other method at each f, Holm correction over the five cloudy fractions.
- **What counts as a benefit:** method 1 beats a comparator "under cloud" only if its mean IoU is higher and Holm-corrected p < 0.05 at f = 0.25, 0.50, 0.75 and 1.00. Anything else is reported as not shown.
- Check: at f = 0, methods 1, 3, 5 and 6 must reproduce `reports/independent_eval/per_lake.csv`.

## Results (2026-12-03; all 50 lakes; `reports/cloud_test/`)
Checks passed: at f = 0, U-Net, forest, NDWI and VV reproduce the independent test exactly (difference 0.0000). The run was interrupted by a laptop crash and resumed from saved lakes (masks are seeded).

| Mean target IoU at simulated cloud | 0% | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| U-Net fused, operational rule (primary) | 0.843 | 0.830 | 0.759 | 0.759 | 0.759 | 0.759 |
| U-Net fused, partial optical kept (secondary) | 0.843 | 0.830 | 0.804 | 0.777 | 0.752 | 0.759 |
| Random forest, radar+terrain below 80% optical (fair) | 0.814 | 0.782 | 0.702 | 0.702 | 0.702 | 0.702 |
| Random forest, original | 0.814 | 0.782 | 0.600 | 0.600 | 0.600 | 0.600 |
| VV < -15 dB | 0.673 | 0.673 | 0.673 | 0.673 | 0.673 | 0.673 |
| NDWI > 0.3 | 0.661 | 0.614 | 0.512 | 0.336 | 0.153 | 0.000 |

- Benefit under cloud **shown** against NDWI, the VV threshold and the original forest.
- **Not shown against the fair forest**: +0.057 IoU at f >= 0.25, Holm p = 0.055, above the preset 0.05.
- Keeping partial optical data scored higher than the operational rule at 25% cloud (0.804 vs 0.759, Holm p = 0.004), not clearly at 50% or 75%. Seen on the test lakes: do not change the pipeline rule and report these lakes as if unseen.

### Ablation models added later the same day (same masks; `ablation_results (1).zip` from Diya)
| Mean target IoU | 0% | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| Optical-only U-Net (partial optical kept) | 0.786 | 0.637 | 0.492 | 0.352 | 0.229 | 0.000 |
| Radar-only U-Net | 0.752 | 0.752 | 0.752 | 0.752 | 0.752 | 0.752 |

- Both reproduce the independent test exactly at 0% cloud; the 4200 earlier rows are unchanged.
- Fused against optical-only under cloud: **benefit shown** (+0.27 at 25%, Holm p < 0.001).
- Fused against radar-only at 25% cloud or more: **not shown** (0.759 against 0.752). The fused model in its radar mode is no better than a dedicated radar model.
- At 0% cloud fused against optical-only is not significant (independent test, p = 0.37).
- Caveat: the optical-only model was not made for missing pixels; a version trained with simulated cloud might degrade less.
- Simulated cloud only (perfect masking, no bright cloud, no shadows).
