"""Build the training array: anomalies (calendar-day climatology removed) and
per-channel standardization, written as one memory-mapped .npy file.

Climatology and normalization statistics use TRAINING seasons only, so no
information from the validation/test period leaks into the model.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .utils import SEASON_DAYS, in_range, season_day, season_of
from .variables import ANOM, NAMES, N_CHANNELS, SOIL

SOIL_IDX = [i for i, n in enumerate(NAMES) if n in SOIL]
ANOM_IDX = [i for i, a in enumerate(ANOM) if a]


def month_files(daily_dir):
    files = sorted(glob.glob(os.path.join(daily_dir, "[12][0-9][0-9][0-9]_[01][0-9].npz")))
    if not files:
        raise SystemExit(f"No daily files in {daily_dir}. Run 01_download.py first.")
    return files


def iter_months(files):
    for f in files:
        z = np.load(f)
        yield z["data"], pd.to_datetime(z["dates"])


def smooth_season(clim, window=31):
    """Centered running mean along axis 0, truncated at the season edges."""
    c = np.cumsum(np.concatenate([np.zeros_like(clim[:1]), clim]), axis=0)
    n = clim.shape[0]
    out = np.empty_like(clim)
    h = window // 2
    for i in range(n):
        lo, hi = max(0, i - h), min(n, i + h + 1)
        out[i] = (c[hi] - c[lo]) / (hi - lo)
    return out


def build(cfg):
    daily_dir, out_dir = cfg["paths"]["daily_dir"], cfg["paths"]["processed_dir"]
    train = cfg["period"]["train_seasons"]
    static = np.load(os.path.join(daily_dir, "static.npz"))
    land = static["lsm"] > 0.5
    files = month_files(daily_dir)
    H, W = land.shape

    # ---- pass 1: calendar-day climatology (raw values, all channels) ----------
    print("pass 1/3: climatology")
    s = np.zeros((SEASON_DAYS, N_CHANNELS, H, W), np.float64)
    cnt = np.zeros(SEASON_DAYS, np.int64)
    n_days = 0
    for data, dates in iter_months(files):
        n_days += len(dates)
        for x, d in zip(data, dates):
            if in_range(season_of(d), train):
                k = season_day(d)
                s[k] += x
                cnt[k] += 1
    if cnt.min() == 0:
        raise SystemExit("Some calendar days have no training data — check the download.")
    clim = smooth_season((s / cnt[:, None, None, None])).astype(np.float32)
    del s

    # ---- pass 2: mean / std per channel of the model inputs ------------------
    print("pass 2/3: normalization statistics")
    m1 = np.zeros(N_CHANNELS)
    m2 = np.zeros(N_CHANNELS)
    nn = np.zeros(N_CHANNELS)
    landf = land.astype(np.float64)
    for data, dates in iter_months(files):
        for x, d in zip(data, dates):
            if not in_range(season_of(d), train):
                continue
            x = x.astype(np.float64)
            x[ANOM_IDX] -= clim[season_day(d), ANOM_IDX]
            for c in range(N_CHANNELS):
                if c in SOIL_IDX:
                    v = x[c][land]
                else:
                    v = x[c].ravel()
                m1[c] += v.sum()
                m2[c] += (v ** 2).sum()
                nn[c] += v.size
    mean = m1 / nn
    std = np.sqrt(np.maximum(m2 / nn - mean ** 2, 1e-12))

    # ---- pass 3: write normalized memmap --------------------------------------
    print("pass 3/3: writing normalized array")
    arr = np.lib.format.open_memmap(os.path.join(out_dir, "norm.npy"), mode="w+",
                                    dtype=np.float32, shape=(n_days, N_CHANNELS, H, W))
    all_dates = []
    i = 0
    for data, dates in iter_months(files):
        for x, d in zip(data, dates):
            x = x.astype(np.float32).copy()
            x[ANOM_IDX] -= clim[season_day(d), ANOM_IDX]
            x = (x - mean[:, None, None].astype(np.float32)) / std[:, None, None].astype(np.float32)
            x[SOIL_IDX] *= land            # ocean soil values are meaningless -> 0
            arr[i] = x
            all_dates.append(d.strftime("%Y-%m-%d"))
            i += 1
    arr.flush()
    np.save(os.path.join(out_dir, "dates.npy"), np.array(all_dates))
    np.save(os.path.join(out_dir, "clim.npy"), clim)
    np.savez(os.path.join(out_dir, "stats.npz"), mean=mean.astype(np.float32),
             std=std.astype(np.float32), land=land, lat=static["lat"], lon=static["lon"])
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump({"n_days": n_days, "shape": [N_CHANNELS, H, W], "channels": NAMES,
                   "first": all_dates[0], "last": all_dates[-1]}, f, indent=1)
    print(f"done: {n_days} days, grid {H}x{W}, saved to {out_dir}")
