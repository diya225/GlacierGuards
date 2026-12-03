"""Check the interim South Lhonak criterion in docs/PREREGISTRATION.md and plot the scores. Run after run_risk.py.

    python scripts/evaluate_risk_interim.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1]
OUT = R / "reports" / "risk"
START, END = pd.Timestamp("2023-06-01"), pd.Timestamp("2023-10-03")
QUIET = ("imja_tsho", "thulagi")


def load(name):
    return pd.read_csv(R / "data" / "risk" / f"{name}.csv", parse_dates=["date"])


OUT.mkdir(parents=True, exist_ok=True)
lines = []
for suffix, label in (("", "per-track series (frozen method)"), ("_plainseries", "plain series (sensitivity only)")):
    sl = load("south_lhonak_risk_nofreeboard" + suffix)
    quiet = {q: load(f"{q}_risk_nofreeboard{suffix}") for q in QUIET}
    w = sl[(sl.date >= START) & (sl.date <= END)].dropna(subset=["ewma"])
    m = w[["date", "ewma"]]
    for q, d in quiet.items():
        m = pd.merge_asof(m, d.dropna(subset=["ewma"])[["date", "ewma"]].rename(columns={"ewma": q}), on="date")
    above = (m.ewma > m[list(QUIET)].max(axis=1)).mean()
    alerts = w.date[w.alert].dt.date.astype(str).tolist()
    lines.append(f"{label}")
    lines.append(f"  (a) South Lhonak EWMA above both quiet lakes on {above:.0%} of {len(m)} dates (needs 70%)")
    lines.append(f"  (b) CUSUM alerts 2023-06-01..10-03: {alerts or 'none'}")
    lines.append(f"  => {'PASS' if above >= 0.7 and alerts else 'FAIL'}")
    lines.append("  window medians (EWMA): " + ", ".join(f"{c} {m[c].median():.2f}" for c in ("ewma",) + QUIET))
    for name, d in {"south_lhonak": sl, **quiet}.items():
        post = d[~d.in_baseline]
        a = d.date[d.alert].dt.date.astype(str).tolist()
        lines.append(f"  {name}: alerts {a or 'none'} ({len(a) / post.date.dt.year.nunique():.2f} per scored year)")
full = load("south_lhonak_risk")
w = full[(full.date >= START) & (full.date <= END)]
lines.append("South Lhonak with freeboard (reported only)")
lines.append(w[["date", "area_km2", "horizontal_gap_m", "z_area", "z_freeboard", "composite", "ewma", "cusum"]].round(2).to_string(index=False))
lines.append("EWMA in the same June-3 Oct window by year (with freeboard): median / max")
for y in range(2018, 2024):
    s = full[(full.date.dt.year == y) & (full.date.dt.month >= 6) & (full.date <= pd.Timestamp(f"{y}-10-03"))].ewma
    lines.append(f"  {y}: {s.median():.2f} / {s.max():.2f}")
lines.append("gap by year (June-Oct) median, 10-90%:")
for y, g in full.groupby(full.date.dt.year).horizontal_gap_m:
    lines.append(f"  {y}: {g.median():.0f} m ({g.quantile(.1):.0f}-{g.quantile(.9):.0f})")
text = "\n".join(lines)
print(text)
(OUT / "south_lhonak_interim_result.txt").write_text(text + "\n", encoding="utf-8")

fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
ax[0].plot(full.date, full.area_km2, ".", ms=4)
ax[0].set_ylabel("lake area (km$^2$)")
ax[1].plot(full.date, full.horizontal_gap_m, ".", ms=4, color="#8c564b")
ax[1].set_ylabel("shore-to-crest gap (m)")
for name, c in (("south_lhonak", "#d62728"), ("imja_tsho", "#1f77b4"), ("thulagi", "#2ca02c")):
    d = load(f"{name}_risk_nofreeboard").dropna(subset=["ewma"])
    ax[2].plot(d.date, d.ewma, ".-", ms=3, lw=0.8, color=c, label=name)
ax[2].set_ylabel("EWMA score\n(area + volume)")
ax[2].legend(ncol=3, fontsize=8)
d = full.dropna(subset=["ewma"])
ax[3].plot(d.date, d.ewma, ".-", ms=3, lw=0.8, color="#d62728", label="EWMA")
ax[3].plot(d.date, d.cusum, lw=0.9, color="k", label="CUSUM (alert above 10)")
ax[3].axhline(10, ls="--", color="grey", lw=0.8)
ax[3].set_ylabel("South Lhonak\nwith freeboard")
ax[3].legend(ncol=2, fontsize=8)
for a in ax:
    a.axvline(pd.Timestamp("2023-10-04"), color="k", ls=":")
    a.axvspan(full.date.min(), full.date.min() + pd.DateOffset(years=2), color="grey", alpha=0.08)
    a.grid(alpha=0.25)
ax[0].set_title("South Lhonak susceptibility score (grey = baseline years, dotted = 4 Oct 2023 outburst)")
fig.tight_layout()
fig.savefig(OUT / "south_lhonak_risk.png", dpi=130)
for f in (R / "data" / "risk").glob("*.csv"):
    (OUT / f.name).write_bytes(f.read_bytes())
