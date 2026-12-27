"""Data hygiene figure for the blog post (Fig H): recording noise, and how much of the loss it takes.

    uv run python blog/figures/make_hygiene_figure.py

Needs the shard store F:/shards/v1_25k_f16. Noise is measured sample to sample: 1.4826 x the median absolute deviation
of the first differences, over sqrt(2) (robust to spikes and to slow changes), on up to N_NOISE random current-clamp
sweeps per dataset (kept cells). Traces: 100 ms of a sweep without spikes (response_max below -20 mV), where the
stimulus has held steady for 200 ms before, mean and linear trend removed, nothing else:
  clean      000020, the median sweep by sample-to-sample noise
  hum        001281 cells dropped for mains hum (parts/001281/*.before_hum.parquet), the median by 50/60 Hz amplitude
  noisy      001746, the 90th-percentile sweep by sample-to-sample noise: its median sweep is clean, its tail is not
Loss: F:/runs/causal_pilot/v3e/val_by_dandiset.csv, cs_v3e at 80k, the same 512 validation windows as in training
(drawn before the hum cells were dropped).
Writes hygiene.png next to this script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STORE = Path("F:/shards/v1_25k_f16")
VAL = Path("F:/runs/causal_pilot/v3e/val_by_dandiset.csv")
RATE = 25_000
MS = RATE / 1000
WIN, SETTLE = int(100 * MS), int(200 * MS)
N_PICK, N_NOISE, SEED = 300, 400, 0

LOSS_COL, HUM_COL, BB_COL, CLEAN_COL = "#257de0", "#f47230", "#8b5cf6", "#191919"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
LABEL = {"000008": "mouse motor cortex", "000020": "mouse visual cortex", "001776": "visual cortical pathways",
         "001893": "mouse locus coeruleus", "001065": "macaque layer 5 ET neurons",
         "001281": "human supragranular pyramidal", "001746": "macaque anterior insula",
         "000636": "human interneurons"}

_mm = {}


def read(row) -> np.ndarray:
    """[L, 2] (stimulus pA, voltage mV) of a sweep-table row, from its shard file."""
    if row.shard not in _mm:
        _mm[row.shard] = np.load(STORE / "data" / row.shard, mmap_mode="r")
    x = _mm[row.shard][int(row.offset):int(row.offset) + int(row.length)].astype(np.float64)
    return x + np.array([row.stim_offset, row.resp_offset])


def fast_noise(v) -> float:
    """Sample-to-sample noise (mV): robust sd of the first differences, over sqrt(2)."""
    dv = np.diff(v)
    return float(1.4826 * np.median(np.abs(dv - np.median(dv))) / np.sqrt(2))


def hum_amp(v) -> float:
    t = np.arange(len(v)) / RATE
    return max(2 * abs(np.mean(v * np.exp(-2j * np.pi * f * t))) for f in (50.0, 60.0))


def steady_window(x) -> np.ndarray | None:
    """100 ms of voltage after the stimulus has held steady (within 2 pA) for 200 ms, nearest the middle of the
    sweep; mean and linear trend removed."""
    n = len(x)
    starts = [s for s in range(SETTLE, n - WIN, WIN // 4)]
    for s in sorted(starts, key=lambda s: abs(s + WIN / 2 - n / 2)):
        if np.ptp(x[s - SETTLE:s + WIN, 0]) <= 2.0:
            v = x[s:s + WIN, 1]
            t = np.arange(WIN)
            return v - np.polyval(np.polyfit(t, v, 1), t)
    return None


def pick(rows: pd.DataFrame, measure, q: float) -> tuple[np.ndarray, int]:
    """The sweep at quantile q of `measure` (on its steady window) among up to N_PICK random rows."""
    got = []
    for _, r in rows.sample(min(N_PICK, len(rows)), random_state=SEED).iterrows():
        v = steady_window(read(r))
        if v is not None:
            got.append((measure(v), v))
    got.sort(key=lambda g: g[0])
    return got[min(int(q * len(got)), len(got) - 1)][1], len(got)


def main():
    s = pd.read_parquet(STORE / "sweeps.parquet")
    cc = s[s.clamp_mode.isin(["CC", "I0"])]
    quiet = cc[cc.response_max < -20]
    part = STORE / "parts" / "001281"
    before = pd.read_parquet(part / "sweeps.before_hum.parquet")
    after = pd.read_parquet(part / "sweeps.parquet")
    dropped = before[~before.cell_uid.isin(after.cell_uid)]
    hum = dropped[dropped.clamp_mode.isin(["CC", "I0"]) & (dropped.response_max < -20)]

    traces = []
    for name, col, rows, measure, q, what in [
            ("clean: mouse visual cortex (000020)", CLEAN_COL, quiet[quiet.dandiset_id == "000020"], fast_noise, 0.5,
             "the median sweep"),
            ("mains hum: a cell of 001281, dropped", HUM_COL, hum, hum_amp, 0.5, "the median dropped sweep"),
            ("noisy: macaque anterior insula (001746)", BB_COL, quiet[quiet.dandiset_id == "001746"], fast_noise,
             0.9, "the 90th-percentile sweep")]:
        v, n = pick(rows, measure, q)
        traces.append((name, col, v, what))
        print(f"{name}: {what} of {n}; noise {fast_noise(v) * 1000:.0f} uV, hum {hum_amp(v) * 1000:.0f} uV")

    val = pd.read_csv(VAL, dtype={"dandiset": str})
    val = val[(val.run == "cs_v3e") & (val.step == 80000)].copy()
    val["share"] = val.windows * val.loss / (val.windows * val.loss).sum()
    val["wshare"] = val.windows / val.windows.sum()
    val = val.sort_values("loss").reset_index(drop=True)
    noise = {}
    for d in val.dandiset:
        g = cc[cc.dandiset_id == d]
        noise[d] = np.array([fast_noise(read(r)[:, 1]) for _, r in
                             g.sample(min(N_NOISE, len(g)), random_state=SEED).iterrows()]) * 1000
        print(d, " ".join(f"p{q}={np.percentile(noise[d], q):.0f}" for q in (10, 50, 90, 99)), "uV")

    fig = plt.figure(figsize=(13, 6.0))
    fig.text(0.015, 0.985, "Recording noise dominates the loss", fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, 0.935, "Noise can't be predicted, so the noisiest recordings take far more of the loss than "
             "their share of the data. Left: 100 ms at rest (steady current; mean and trend removed, nothing else).\n"
             "Middle: sample-to-sample noise across each dataset's sweeps. Right: cs_v3e's validation loss. "
             "Cells with hum were dropped whole, not filtered: 205 cells, 7,106 sweeps.",
             fontsize=9, color=INK2, va="top", linespacing=1.5)

    t = np.arange(WIN) / MS
    lim = max(np.abs(v).max() for _, _, v, _ in traces) * 1.05
    for k, (name, col, v, what) in enumerate(traces):
        a = fig.add_axes([0.02, 0.60 - k * 0.215, 0.30, 0.14])
        a.plot(t, v, color=col, lw=0.6)
        a.set_ylim(-lim, lim), a.set_xlim(0, t[-1]), a.axis("off")
        a.text(0, 1.2, name, transform=a.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
        a.text(0, 1.0, f"{what}; noise {fast_noise(v) * 1000:.0f} µV, 50 Hz {hum_amp(v) * 1000:.0f} µV",
               transform=a.transAxes, fontsize=8, color=INK2, va="bottom")
        if k == len(traces) - 1:
            y0 = -lim * 1.1
            a.plot([t[-1] - 20, t[-1]], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
            a.plot([t[-1], t[-1]], [y0, y0 + 1], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
            a.text(t[-1] - 10, y0 - lim * 0.05, "20 ms", ha="center", va="top", fontsize=8, color=INK2)
            a.text(t[-1] + 1.5, y0 + 0.5, "1 mV", ha="left", va="center", fontsize=8, color=INK2)

    y = np.arange(len(val))
    cols = [BB_COL if d == "001746" else HUM_COL if d == "001281" else LOSS_COL for d in val.dandiset]
    a = fig.add_axes([0.53, 0.12, 0.17, 0.62])
    for k, d in enumerate(val.dandiset):
        p10, p50, p90, p99 = np.percentile(noise[d], [10, 50, 90, 99])
        a.plot([p10, p90], [k, k], color=cols[k], lw=3.5, solid_capstyle="butt", alpha=0.45)
        a.plot([p50], [k], "o", color=cols[k], ms=5)
        a.plot([p99], [k], "|", color=cols[k], ms=9, mew=1.5)
    a.set_xscale("log"), a.set_xlim(2, 3000)
    a.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    a.set_yticks(y, [f"{LABEL[d]}  {d}" for d in val.dandiset], fontsize=8.5)
    a.set_xlabel("sample-to-sample noise (µV)")
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.xaxis.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
    a.set_title("noise across sweeps", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    a.text(0, -0.17, "dot: median; bar: 10th-90th percentile; tick: 99th", transform=a.transAxes, fontsize=7.8,
           color=INK2)

    a = fig.add_axes([0.73, 0.12, 0.15, 0.62])
    a.barh(y, val.loss, color=cols, height=0.62)
    a.set_yticks(y, [])
    for k, r in enumerate(val.itertuples()):
        a.text(r.loss + 0.015, k, f"{r.wshare:.0%} of windows,\n{r.share:.0%} of the loss", va="center",
               fontsize=7.6, color=INK2, linespacing=1.2)
    a.set_xlim(0, val.loss.max() * 1.6)
    a.set_xlabel("validation loss per window")
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.xaxis.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
    a.set_title("validation loss", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    out = HERE / "hygiene.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    print(out)


if __name__ == "__main__":
    main()
