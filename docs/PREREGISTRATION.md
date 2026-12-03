# Milestone 7 and 8 preregistration

Status: FROZEN on 2026-12-03, before any real lake was scored. The owner delegated the open decisions to Claude. The time of freezing is only provable once this file is committed.

## What the score is
A susceptibility score: how unusual a lake's recent area growth, shoreline-to-crest gap and volume are against its own earlier years. It is not a prediction of dam failure or of a date.

## Lakes
South Lhonak (hindcast, burst 2023-10-04), Imja Tsho, Tsho Rolpa, Lower Barun, Thulagi. Area series for Tsho Rolpa and Lower Barun are not built yet.

## Method (values in `configs/pipeline.yaml`)
- Series: lake-specific area, one scene per Sentinel-1 date, per-orbit-track offsets estimated on the baseline window and removed, then a trailing 3-scene median.
- Area growth: Sen's slope over 90 days (at least 5 scenes spanning 60 days or more), standardised against the same season (+-30 days) of previous years; all earlier rates and a low-confidence flag when fewer than 3 earlier years. SD floor: baseline scene-to-scene noise divided by the window length in years.
- Freeboard: decline of the horizontal gap (trailing 365 days, at least 12 scenes), standardised the same way. Vertical freeboard is reported only for lakes without an outlet channel and is not in the score.
- Volume: rate of log volume from the Huggel (2002) and Wang (2012) relations. It is a function of area, so it repeats the area signal.
- Weights (area, freeboard, volume): 0.40 / 0.35 / 0.25; outlet lakes 0.45 / 0.30 / 0.25. Missing components are renormalised and listed per scene.
- EWMA lambda 0.2 per 6 days (time-aware). CUSUM k = 0.5, h = 10 on the composite (planned value was 4.5).
- Baseline window: first 2 years of each series. Because the first year has no earlier year to compare with, the CUSUM mean and spread come from the second year only.

## Known problem found on synthetic data (2026-12-03)
On flat series with white noise only (40 random seeds, 5 scored years each) the CUSUM at h = 4.5 raised about 0.9 alerts per lake-year. h = 10 gave about 0.36 and h = 20 about 0.14. The cause is that 90-day slopes of neighbouring scenes are strongly correlated (lag-1 about 0.84), while textbook CUSUM limits assume independent values. The 60-day minimum span was added after the same synthetic test. No real lake score was looked at.

## Success criterion
Full criterion (needs all five lakes; not testable yet): South Lhonak's EWMA score ranks in the top two of the five lakes on at least 70% of scored dates from 2023-04-04 to 2023-10-03, and each quiet lake raises no more than one CUSUM alert per lake-year. South Lhonak has no scenes before June in that window, so in practice it covers June to 3 October 2023.

Interim criterion (this run): all lakes scored WITHOUT freeboard (area and volume only) so they are comparable, because Imja Tsho and Thulagi have no crest points. South Lhonak passes only if (a) its EWMA is above both Imja Tsho's and Thulagi's (latest value on or before each date) on at least 70% of its dates from 2023-06-01 to 2023-10-03, and (b) it has at least one CUSUM alert in that period. Quiet lakes are held to at most one alert per lake-year. South Lhonak's score with freeboard is reported beside it, not used for pass or fail. Lead time is reported; no claim that the date was predicted.

## Decisions taken on 2026-12-03
1. Series: per-track offsets removed. The plain series is reported as a sensitivity check only.
2. Weights: 0.40 / 0.35 / 0.25, outlet lakes 0.45 / 0.30 / 0.25 (the project's literature starting values; written justification still to do).
3. CUSUM h = 10.
4. South Lhonak and Tsho Rolpa have outlet channels.
5. Crest points: team CSVs, dropping South Lhonak C8, C9 and Tsho Rolpa C3, C4; lowest remaining point flagged. Dam height and width are DEM-only and not used in the score.

## What had already been seen before this was written
The M6 area series and burst-detector results for South Lhonak, Imja Tsho and Thulagi, including an exploratory August to September 2023 rise at South Lhonak. The criterion is therefore not fully blind.

## Addendum, 2026-12-03: other outburst lakes (written before their scores were computed)
Added after the South Lhonak result was seen; the earlier sections are unchanged. Lakes: Lower Ngole (burst 2024-08-16), Jinwuco (2020-06-26), Chamai (2021-10-05). South Lhonak is re-read under the same rule. Quiet lakes: Imja Tsho, Thulagi.

- Recipe: area and volume only, frozen settings (per-track offsets removed, h = 10), weights chosen by each lake's `has_outlet_channel` flag as it stands in `lakes.yaml`.
- Window: the 120 days before the burst date.
- Evaluable: at least one composite score inside the window. Otherwise "not evaluable".
- Pass: (a) at least one CUSUM alert in the window AND (b) EWMA above both quiet lakes' latest value on at least 70% of the window's scored dates. The quiet-lake series end in October 2023, so for a later burst (b) uses the same calendar days in 2023.
- Chance check: share of quiet-lake season-years (June to November) with at least one alert, reported beside the results.
- All four lakes are reported whatever the outcome. Their M6 area series had already been seen, so this is not blind.
- Date coverage (checked before scoring): Jinwuco has only June scenes before its burst in 2020, so it is expected to be not evaluable.
