"""POST-HOC sensitivity of the South Lhonak alert to the score's settings. Done after the result was known.

It does not select settings. The grid below was fixed before running it, and every combination is reported,
for South Lhonak and the quiet lakes alike.

    python scripts/sensitivity_risk.py        (after run_risk.py has written data/risk/)
"""
import copy
import itertools
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))

import numpy as np
import pandas as pd
import yaml

from src.risk.risk_score import cusum, risk_series

OUT = R / "reports" / "risk" / "sensitivity"
START, END = pd.Timestamp("2023-06-01"), pd.Timestamp("2023-10-03")
QUIET = ("imja_tsho", "thulagi")
H = (4.5, 6, 8, 10, 15, 20)
K = (0.25, 0.5, 1.0)
WINDOW = {60: 40, 90: 60, 120: 80}          # growth window days: minimum span days
BASE_YEARS = (2, 3)
SERIES = ("per_track", "plain")
STEPS = (0.2, 0.3, 0.4, 0.5, 0.6)
WEIGHTS = [w for w in itertools.product(STEPS, repeat=3) if abs(sum(w) - 1) < 1e-9]   # area, freeboard, volume
FROZEN = dict(h=10, k=0.5, window=90, base=2, series="per_track")

cfg = yaml.safe_load(open(R / "configs" / "pipeline.yaml", encoding="utf-8"))
lakes = {l["id"]: l for l in yaml.safe_load(open(R / "configs" / "lakes.yaml", encoding="utf-8"))["lakes"]}


def inputs(lake):
    d = pd.read_csv(R / "data" / "predictions" / lake / "area_series.csv", parse_dates=["date"])
    d = d.sort_values("date").reset_index(drop=True)
    trk = {}
    for f in (R / "data" / "raw" / lake / "s1").glob("*_meta.json"):
        m = json.loads(f.read_text())
        trk[m["date"]] = m["properties"].get("relativeOrbitNumber_start")
    df = pd.DataFrame({"date": d.date, "area_km2": d.lake_area_m2 / 1e6, "track": d.date.dt.strftime("%Y-%m-%d").map(trk)})
    if lake == "south_lhonak":
        g = pd.read_csv(R / "data" / "risk" / "south_lhonak_risk.csv", parse_dates=["date"])
        assert (g.date.to_numpy() == df.date.to_numpy()).all()
        df["gap_m"] = g.horizontal_gap_m
    return df


def z_scores(df, lake, window, base, series, freeboard):
    c = copy.deepcopy(cfg["risk"])
    c.update(growth_window_days=window, growth_min_span_days=WINDOW[window], baseline_years=base)
    x = df if series == "per_track" else df.drop(columns="track")
    if not freeboard:
        x = x.drop(columns="gap_m", errors="ignore")
    return risk_series(x, c, cfg["volume_scaling"], lakes[lake]["dam"]["has_outlet_channel"])


def alerts(r, weights, h, k):
    zm = r[["z_area", "z_freeboard", "z_volume"]].to_numpy(float)
    w = np.where(np.isfinite(zm), weights, 0.0)
    tot = w.sum(axis=1)
    comp = np.divide((w * np.nan_to_num(zm)).sum(axis=1), tot, out=np.full(len(r), np.nan), where=tot > 0)
    base = r.in_baseline.to_numpy()
    c = cfg["risk"]["cusum"]
    ref = comp[base & np.isfinite(comp)]
    mu, sd = (ref.mean(), max(ref.std(ddof=1), c["sigma0_floor"])) if len(ref) >= c["min_baseline_obs"] else (0.0, 1.0)
    _, a = cusum(comp, mu, sd, k, h, ~base)
    scored = ~base & np.isfinite(comp)
    return a, scored


def frozen_weights(lake):
    w = cfg["risk"]["outlet_lake_fallback" if lakes[lake]["dam"]["has_outlet_channel"] else "weights"]
    return (w["area_growth"], w["freeboard"], w["volume"])


def season_counts(r, a, scored, exclude_2023=False):
    """(season-years with at least one alert, scored season-years, alerts)."""
    y = r.date.dt.year.to_numpy()
    years = [v for v in np.unique(y[scored]) if not (exclude_2023 and v == 2023)]
    return sum(a[y == v].any() for v in years), len(years), int(a[np.isin(y, years)].sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {l: inputs(l) for l in ("south_lhonak", *QUIET)}
    rows = []
    for window, base, series in itertools.product(WINDOW, BASE_YEARS, SERIES):
        full = z_scores(data["south_lhonak"], "south_lhonak", window, base, series, True)
        red = {l: z_scores(data[l], l, window, base, series, False) for l in data}
        for h, k in itertools.product(H, K):
            key = dict(window=window, base=base, series=series, h=h, k=k)
            q_hit = q_n = q_al = 0
            for q in QUIET:
                a, s = alerts(red[q], frozen_weights(q), h, k)
                x = season_counts(red[q], a, s)
                q_hit, q_n, q_al = q_hit + x[0], q_n + x[1], q_al + x[2]
            variants = [("area_volume", red["south_lhonak"], frozen_weights("south_lhonak"))]
            variants += [("full", full, w) for w in WEIGHTS]
            for recipe, r, w in variants:
                a, s = alerts(r, w, h, k)
                inwin = ((r.date >= START) & (r.date <= END)).to_numpy()
                hit, n, al = season_counts(r, a, s, exclude_2023=True)
                first = r.date[a & inwin]
                rows.append(dict(key, recipe=recipe, w_area=w[0], w_freeboard=w[1], w_volume=w[2],
                                 sl_alert_before_burst=bool(len(first)),
                                 first_alert=first.iloc[0].date().isoformat() if len(first) else "",
                                 sl_other_years_alerted=hit, sl_other_years=n,
                                 quiet_years_alerted=q_hit, quiet_years=q_n, quiet_alerts_per_lake_year=q_al / q_n))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "all_combinations.csv", index=False)

    # the recombination must reproduce the frozen runs
    m = np.logical_and.reduce([t[k] == v for k, v in FROZEN.items()])
    f = t[m & (t.recipe == "area_volume")].iloc[0]
    assert f.sl_alert_before_burst and f.first_alert == "2023-09-25", f.to_dict()
    fw = frozen_weights("south_lhonak")
    g = t[m & (t.recipe == "full") & np.isclose(t.w_area, 0.5) & np.isclose(t.w_freeboard, 0.3)]
    own, s = alerts(z_scores(data["south_lhonak"], "south_lhonak", 90, 2, "per_track", True), fw, 10, 0.5)
    assert own.sum() == 0

    lines = ["POST-HOC sensitivity analysis (run after the result was known). No setting is selected from it."]
    for recipe, x in t.groupby("recipe"):
        before = x.sl_alert_before_burst.mean()
        other = x.sl_other_years_alerted.sum() / x.sl_other_years.sum()
        quiet = x.quiet_years_alerted.sum() / x.quiet_years.sum()
        spec = x[x.sl_alert_before_burst & (x.sl_other_years_alerted == 0) & (x.quiet_alerts_per_lake_year <= 1)]
        strict = x[x.sl_alert_before_burst & (x.sl_other_years_alerted == 0) & (x.quiet_years_alerted == 0)]
        lines += [f"\n{recipe}: {len(x)} combinations",
                  f"  South Lhonak alert before the 2023 burst: {before:.0%} of combinations",
                  f"  share of season-years with an alert: South Lhonak 2023 {before:.0%}, South Lhonak earlier years {other:.0%}, quiet lakes {quiet:.0%}",
                  f"  alert in 2023, none in earlier South Lhonak years, quiet <= 1 per lake-year: {len(spec) / len(x):.0%}",
                  f"  alert in 2023 and no alert anywhere else: {len(strict) / len(x):.0%}"]
        for col in ("h", "k", "window", "base", "series"):
            lines.append(f"  by {col}: " + ", ".join(f"{v}: {y.sl_alert_before_burst.mean():.0%} (quiet {y.quiet_years_alerted.sum() / y.quiet_years.sum():.0%})" for v, y in x.groupby(col)))
        if recipe == "full":
            lines.append("  by freeboard weight: " + ", ".join(f"{v}: {y.sl_alert_before_burst.mean():.0%}" for v, y in x.groupby("w_freeboard")))
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a_, recipe, title in zip(ax, ("area_volume", "full"), ("area + volume", "full score (with gap)")):
        x = t[t.recipe == recipe].groupby("h")[["sl_alert_before_burst", "sl_other_years_alerted", "sl_other_years", "quiet_years_alerted", "quiet_years"]].sum()
        n = t[t.recipe == recipe].groupby("h").size()
        a_.plot(x.index, 100 * x.sl_alert_before_burst / n, "o-", color="#d62728", label="South Lhonak, 2023 before burst")
        a_.plot(x.index, 100 * x.sl_other_years_alerted / x.sl_other_years, "s--", color="#ff9896", label="South Lhonak, earlier years")
        a_.plot(x.index, 100 * x.quiet_years_alerted / x.quiet_years, "^-", color="#1f77b4", label="quiet lakes")
        a_.axvline(10, color="grey", ls=":")
        a_.set_title(title)
        a_.set_xlabel("alert threshold h")
        a_.grid(alpha=0.25)
    ax[0].set_ylabel("season-years with an alert (%)")
    ax[0].legend(fontsize=8)
    fig.suptitle("Post-hoc sensitivity: how often an alert occurs (dotted = frozen threshold)")
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity.png", dpi=130)


if __name__ == "__main__":
    main()
