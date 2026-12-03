"""Apply the PREREGISTRATION addendum to every outburst lake (area + volume score). Run after run_risk.py --no-freeboard.

    python scripts/evaluate_risk_bursts.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1]
OUT = R / "reports" / "risk"
BURSTS = {"south_lhonak": "2023-10-04", "thame_lower_ngole": "2024-08-16", "jinwuco": "2020-06-26", "chamai": "2021-10-05"}
QUIET = ("imja_tsho", "thulagi")


def load(lake, suffix):
    return pd.read_csv(R / "data" / "risk" / f"{lake}_risk_nofreeboard{suffix}.csv", parse_dates=["date"])


rows, text = [], []
for suffix, series in (("", "per-track (frozen)"), ("_plainseries", "plain (sensitivity)")):
    quiet = {q: load(q, suffix) for q in QUIET}
    years = [g.alert.any() for d in quiet.values() for _, g in d[~d.in_baseline].groupby(d.date.dt.year)]
    text.append(f"{series}: quiet-lake season-years with an alert: {sum(years)} of {len(years)}")
    for lake, burst in BURSTS.items():
        b = pd.Timestamp(burst)
        d = load(lake, suffix)
        w = d[(d.date >= b - pd.Timedelta(days=120)) & (d.date < b)].dropna(subset=["composite"])
        r = dict(series=series, lake=lake, burst=burst, scored_dates=len(w), alerts="", above_quiet="", median_ewma="",
                 other_alerts=", ".join(d.date[d.alert & ~d.date.isin(w.date)].dt.strftime("%Y-%m-%d")))
        if len(w):
            m = pd.DataFrame({"date": w.date.to_numpy(), "ewma": w.ewma.to_numpy()})
            m["ref"] = m.date.where(m.date.dt.year <= 2023, m.date.map(lambda t: t.replace(year=2023)))
            for q, x in quiet.items():
                x = x.dropna(subset=["ewma"])[["date", "ewma"]].rename(columns={"date": "ref", "ewma": q})
                m = pd.merge_asof(m.sort_values("ref"), x, on="ref")
            above = (m.ewma > m[list(QUIET)].max(axis=1)).mean()
            alerts = w.date[w.alert].dt.strftime("%Y-%m-%d").tolist()
            r.update(alerts=", ".join(alerts), above_quiet=round(float(above), 2), median_ewma=round(float(w.ewma.median()), 2),
                     result="PASS" if alerts and above >= 0.7 else "FAIL")
        else:
            r["result"] = "NOT EVALUABLE"
        rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(OUT / "outburst_lakes_summary.csv", index=False)
text.append(t.to_string(index=False))
print("\n".join(text))
(OUT / "outburst_lakes_summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")

fig, ax = plt.subplots(len(BURSTS), 2, figsize=(13, 10))
for row, (lake, burst) in zip(ax, BURSTS.items()):
    d = load(lake, "")
    row[0].plot(d.date, d.area_km2, ".", ms=3)
    row[0].set_ylabel(f"{lake}\narea (km$^2$)")
    s = d.dropna(subset=["ewma"])
    row[1].plot(s.date, s.ewma, ".", ms=4, color="#d62728")
    row[1].plot(s.date[s.alert], s.ewma[s.alert], "o", ms=10, mfc="none", color="k")
    row[1].set_ylabel("EWMA score")
    for a in row:
        a.axvline(pd.Timestamp(burst), color="k", ls=":")
        a.axvspan(d.date.min(), d.date.min() + pd.DateOffset(years=2), color="grey", alpha=0.08)
        a.set_xlim(d.date.min(), d.date.max())
        a.grid(alpha=0.25)
ax[0, 0].set_title("lake area (dotted = outburst, grey = baseline)")
ax[0, 1].set_title("area + volume score (circle = alert)")
fig.tight_layout()
fig.savefig(OUT / "outburst_lakes_risk.png", dpi=130)
