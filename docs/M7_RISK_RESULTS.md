# Milestone 7: South Lhonak susceptibility score (run 2026-12-03)

Settings and criterion were fixed in `docs/PREREGISTRATION.md` before scoring (freeze not yet committed to git). Outputs: `reports/risk/`. Reproduce:

    python src/risk/run_risk.py --lake south_lhonak --stack-subdir stacked_s1date            (with freeboard)
    ... add --no-freeboard and/or --no-per-track; same for imja_tsho and thulagi
    python scripts/evaluate_risk_interim.py

## Conclusion
**The score gives no convincing evidence that South Lhonak's susceptibility was elevated before 4 October 2023.** The interim criterion passes as written, but the pass is weak.

## Interim criterion (area and volume only; Imja Tsho and Thulagi as quiet lakes)
| | per-track series (frozen method) | plain series |
|---|---|---|
| South Lhonak EWMA above both quiet lakes, June to 3 Oct 2023 | 100% of 9 dates | 100% of 9 dates |
| South Lhonak CUSUM alert | 2023-09-25 | 2023-09-28 |
| Verdict | pass | pass |
| Quiet-lake alerts per scored year | Imja 0.40, Thulagi 0 | Imja 0.40, Thulagi 0 |

## Why the pass is weak
- Only 9 dates (11 August to 28 September) have a score, because a growth rate needs 60 days of scenes.
- The composite before the burst is about 0.3 to 0.7, less than one standard deviation of the lake's own earlier years.
- The CUSUM alert comes from a very narrow baseline: 12 correlated values from autumn 2018 (spread 0.04, so the 0.25 floor applies).
- Imja Tsho scored strongly negative in August 2023, so ranking above it is easy.
- **With freeboard included (the full method) there is no alert**, the CUSUM stays near zero, and the June to October 2023 EWMA (median -0.42, maximum 0.37) is the lowest of 2018 to 2023.

## Freeboard proxy at South Lhonak
The shore-to-crest gap stayed near 200 m (yearly medians 196 to 205 m) from 2017 to the burst: the lake grew at its glacier end, not towards the dam. A horizontal gap therefore carries no pre-burst information here. After the burst it is about 400 m and stays there through November 2023. This is exploratory and post-event, and the model is known to miss ice- and sediment-laden water on early post-burst images. One August 2017 scene gives about 1165 m (bad mask).

## Not done
- The full five-lake ranking: Tsho Rolpa and Lower Barun have no area series, and Imja Tsho and Thulagi have no crest points.
- Weight-grid robustness.
- Dam height and width are DEM-only and low confidence; they are not used in the score.
- Crest points are DEM-checked, not field verified. South Lhonak uses 7 points (C8, C9 dropped), Tsho Rolpa 9 (C3, C4 dropped; lowest is C5, 4551.0 m).

## Other outburst lakes (addendum run, 2026-12-03)
Area and volume only, same frozen settings; rule written in `docs/PREREGISTRATION.md` (addendum) before scoring. Full table: `reports/risk/outburst_lakes_summary.txt`; figure: `outburst_lakes_risk.png`; script: `scripts/evaluate_risk_bursts.py`.

| Lake (burst) | Scored dates in the 120 days before | Alert in window | EWMA above both quiet lakes | Result | Alerts at other times |
|---|---|---|---|---|---|
| South Lhonak (2023-10-04) | 9 | 2023-09-25 | 100% | pass (weak, see above) | 0 |
| Lower Ngole (2024-08-16) | 4 | none | 0% | fail | 5 |
| Jinwuco (2020-06-26) | 0 | - | - | not evaluable | 1 (2021, after the burst) |
| Chamai (2021-10-05) | 10 | none | 30% | fail | 4 (one on 2021-10-09, after the burst) |

Totals: 1 weak pass of 3 evaluable lakes. Quiet lakes had an alert in 2 of 10 season-years. Lower Ngole and Chamai raised alerts in ordinary years but none before their bursts. The plain series gives the same pass/fail results. **The score does not show skill at identifying a coming outburst.** With three evaluable events this cannot establish that no area-based signal exists. M6 area series had been seen beforehand (not blind).

## Post-hoc sensitivity analysis (2026-12-03, done after the result was known)
`scripts/sensitivity_risk.py`; every combination in `reports/risk/sensitivity/all_combinations.csv`, summary and figure beside it. Grid: CUSUM h 4.5 to 20, k 0.25/0.5/1, growth window 60/90/120 d, baseline 2 or 3 years, per-track or plain series; full score also over 15 weight sets. No setting is chosen from it.

| Share of season-years with an alert | South Lhonak 2023 (before burst) | South Lhonak earlier years | Quiet lakes |
|---|---|---|---|
| Area + volume (216 combinations) | 43% | 8% | 11% |
| Full score with gap (3240 combinations) | 0% | 0% | 11% |

- Area + volume: alerts are more frequent in South Lhonak 2023 than in other years, but fewer than half of the settings raise one. At the frozen h = 10 it is 53%; at h = 15, 17%; with the plain series 31%, per-track 54%.
- 20% of area + volume combinations alert in 2023 and nowhere else.
- The full score never alerts at South Lhonak in any year at any setting.
- The combinations share the same data and are not independent: these shares are not probabilities or significance levels. One lake, one event.

## Teammate crest points for Lower Ngole and Jinwuco (checked 2026-12-06, `scripts/check_crest_points.py`)
Neither file is usable as crest points, and neither was used for any score. Coordinates and elevations match the DEM (within 2.1 m), but the points are not on a dam crest:
- Lower Ngole (9 points): C2 to C9 are 11 to 50 m **below** the DEM lake level, 120 to 220 m from the shore, on the downslope face. The ridge along each line from the shore is 25 to 54 m higher than the point. The lake is 0.045 km2; the DEM spill level is only 2.1 m above the lake.
- Jinwuco (10 points): all 74 to 148 m **above** the DEM lake level, 78 to 228 m from the shore, on the hillslope (ground at 600 m out is 210 to 380 m higher than the points). The DEM spill level is 1.5 m above the lake and 1.8 km from the nearest point. The CSV `shore_to_point_m` values (250 to 990 m) are along oblique lines and are not the true gaps.
- Both look like an automatic fan-of-lines tool run with an unsuitable centre or search window.
- For lakes this small the 30 m DEM cannot resolve a crest that stands only a few metres above the water.
