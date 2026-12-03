# Outburst-detection baseline (test 3)

## Rules (written 2026-12-03, before any baseline series was computed)
- Question: does the U-Net area series detect outburst drops better than a one-line water threshold?
- Baselines: (1) NDWI_green > 0.3 (optical); (2) VV < -15 dB (radar). Thresholds are the ones fixed for the independent test on 2026-11-09; none are tuned here.
- Same stacks, same lake region (`roi.npy`) and same detector as the U-Net (`burst_detection.py`: 4 robust sigma, pairs <= 15 days apart; plain and per-track modes).
- NDWI scenes are used only when NDWI is valid on at least 80% of the lake region; other scenes are dropped, not counted as zero area. Clouds are not masked beyond the existing scene cloud filter.
- Detected: a flag from the burst date up to 30 days after it. False alarms: flags before the burst; for quiet lakes, all flags. The same rule is applied to the U-Net series.
- "Not evaluable" when the detector reports a degenerate noise estimate.
- Lakes: South Lhonak, Lower Ngole, Jinwuco, Chamai (outburst); Imja Tsho, Thulagi (quiet). All reported.
- Not blind: the U-Net results for these lakes were already known.

## Results (2026-12-03; table in `reports/outburst_baseline/summary.csv`)
| Method, mode | Outbursts detected (of 4) | False alarms, outburst lakes before burst | False alarms, quiet lakes |
|---|---|---|---|
| U-Net, plain | 2 (South Lhonak, Lower Ngole) | 3 | 2 |
| VV < -15 dB, plain | 0 | 11 (9 at Chamai) | 0 |
| U-Net, per-track | 4 (Chamai doubtful) | 19 | 15 |
| VV < -15 dB, per-track | 3 (South Lhonak, Lower Ngole, Jinwuco) | 11 | 4 |
| NDWI > 0.3, plain | 1 (South Lhonak); other three outburst lakes not evaluable | 5 | none counted; both quiet lakes not evaluable |

- Plain detector: the U-Net series does better than the radar threshold.
- Per-track detector: the radar threshold finds the same three clear cases, on the same dates, with far fewer false alarms (15 against 34 in total). The U-Net adds no demonstrated value in this mode.
- Chamai, U-Net per-track: the flag (2021-10-25, 20 days after) passes the 30-day rule written for this test, but M6 treats Chamai as missed; autumn freezing and 8 earlier false alarms make it doubtful.
- South Lhonak flags are not a valid drainage measurement (see M6), for any method.
- NDWI fails mainly for lack of usable optical scenes (17 to 117 of the Sentinel-1 dates per lake).
- Four events only; no significance test is possible.
