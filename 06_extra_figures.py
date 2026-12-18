"""Step 6 (optional) — extra thesis figures.

    python 06_extra_figures.py              # everything (~10–20 min, runs the 4 models)
    python 06_extra_figures.py --data-only  # only the ERA5 figures (1–2 min, no models)

Part A (ERA5 only)  : heatwave climate and land–atmosphere physics   -> fig_x01 … fig_x07
Part B (models)     : maps of forecast error, case-study maps, etc.  -> fig_x08 … fig_x14
Part C (from CSVs)  : extra views of the scores of 04_evaluate.py    -> fig_x15 … fig_x17

Everything goes to outputs/extra/, plus extra_stats.json with the numbers quoted in the thesis.
The test-period bias correction is the same as in 04_evaluate.py.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hw import plots  # noqa: E402  (also sets the common figure style)
from hw.data import Store  # noqa: E402
from hw.evaluate import (MODELS, forecast, heatwave_flags, observed, physical,  # noqa: E402
                         saws_threshold, south_africa_mask)
from hw.utils import load_config, pick_device, season_day, season_of  # noqa: E402
from hw.variables import ANOM, IDX  # noqa: E402

COL, LABEL, INK, MUTED = plots.COL, plots.LABEL, plots.INK, plots.MUTED
MONTHS = [10, 11, 12, 1, 2, 3]
MNAME = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar"}
# unit conversion of anomalies: (scale, unit)
UNITS = {"tmax": (1, "°C"), "tmin": (1, "°C"), "t2m": (1, "°C"), "sm1": (1, "m³ m⁻³"),
         "sm3": (1, "m³ m⁻³"), "lh": (1, "W m⁻²"), "sh": (1, "W m⁻²"),
         "z500": (1 / 9.80665, "gpm"), "msl": (0.01, "hPa"), "nswr": (1, "W m⁻²")}
NICE = {"tmax": "Tmax", "tmin": "Tmin", "t2m": "T2m", "sm1": "Soil moisture 0–7 cm",
        "sm3": "Soil moisture 28–100 cm", "lh": "Latent heat flux", "sh": "Sensible heat flux",
        "z500": "Geopotential height 500 hPa", "msl": "Mean sea-level pressure",
        "nswr": "Net short-wave radiation"}
LAND_ONLY = {"tmax", "tmin", "t2m", "sm1", "sm3", "lh", "sh", "nswr"}


def save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("  wrote", name)


def anomaly_all(store, clim, v, sd_all):
    """Physical anomaly of variable v for every day of the record: (N, H, W)."""
    c = IDX[v]
    a = np.asarray(store.arr[:, c], dtype=np.float32) * store.std[c] + store.mean[c]
    if not ANOM[c]:
        a = a - clim[sd_all, c]
    return a * UNITS[v][0]


def mapax(ax, store, region, field, cmap, vmin, vmax, title, land_only=True):
    shown = np.where(store.land.astype(bool), field, np.nan) if land_only else field
    im = plots._map(ax, shown, store, region, cmap, vmin, vmax, title)
    ax.set_xlim(12, 36)
    ax.set_ylim(-36, -20)
    ax.set_xlabel("")
    ax.set_ylabel("")
    return im


def sym(*arrays, q=98):
    v = np.nanpercentile(np.abs(np.concatenate([np.ravel(a) for a in arrays])), q)
    return float(v) if v > 0 else 1.0


# ==========================================================================
# Part A — ERA5 only
# ==========================================================================
def part_a(store, cfg, clim, region, out, stats):
    print("Part A: ERA5 heatwave climate and land–atmosphere physics")
    dates = store.dates
    sd_all = np.array([season_day(d) for d in dates])
    seasons = np.array([season_of(d) for d in dates])
    train = cfg["period"]["train_seasons"]
    is_train = (seasons >= train[0]) & (seasons <= train[1])

    thr, monthly = saws_threshold(store, cfg, clim)          # monthly in order 1,2,3,10,11,12
    c = IDX["tmax"]
    tmax_raw = (np.asarray(store.arr[:, c], np.float32) * store.std[c] + store.mean[c]
                + clim[sd_all, c] - 273.15)
    hw = np.zeros(tmax_raw.shape, bool)
    for s in np.unique(seasons):
        ii = np.where(seasons == s)[0]
        hw[ii] = heatwave_flags(tmax_raw[ii] >= thr, cfg["evaluation"]["heatwave_min_days"])
    area = hw[:, region].mean(1) * 100
    national = area >= 5.0

    A = {v: anomaly_all(store, clim, v, sd_all)
         for v in ["tmax", "tmin", "sm1", "sm3", "lh", "sh", "z500", "msl", "nswr"]}
    sa = {v: a[:, region].mean(1) for v, a in A.items()}

    # ---- x01: monthly mean Tmax maps ---------------------------------------
    order = [1, 2, 3, 10, 11, 12]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
    for a, m in zip(ax.ravel(), MONTHS):
        im = mapax(a, store, region, monthly[order.index(m)], "YlOrRd", 15, 38,
                   f"{MNAME[m]}: SA mean {monthly[order.index(m)][region].mean():.1f} °C")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean daily Tmax (°C)")
    fig.suptitle("Mean daily maximum temperature per month, training seasons 1985/86–2014/15", y=0.98)
    save(fig, out, "fig_x01_monthly_tmax_maps.png")

    # ---- x02: composite anomalies on national heatwave days -----------------
    comp_vars = ["tmax", "tmin", "sm1", "lh", "sh", "z500"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
    stats["composite_sa_mean"] = {}
    for a, v in zip(ax.ravel(), comp_vars):
        f = A[v][national].mean(0)
        lim = sym(f[store.land.astype(bool)] if v in LAND_ONLY else f)
        cmap = "BrBG" if v in ("sm1", "lh") else "RdBu_r"
        im = mapax(a, store, region, f, cmap, -lim, lim, f"{NICE[v]} ({UNITS[v][1]})",
                   land_only=v in LAND_ONLY)
        if v == "z500":
            a.set_xlim(8, 47.5)
            a.set_ylim(-41.5, -10)
        fig.colorbar(im, ax=a, shrink=0.8)
        stats["composite_sa_mean"][v] = round(float(f[region].mean()), 4)
    fig.suptitle(f"Average anomaly on the {national.sum()} national heatwave days (≥ 5 % of South Africa), "
                 "1985/86–2022/23", y=0.99)
    save(fig, out, "fig_x02_heatwave_composite_maps.png")

    # ---- x03: lag composite around event start ------------------------------
    ev = pd.read_csv(os.path.join(cfg["paths"]["output_dir"], "explore", "heatwave_events.csv"),
                     parse_dates=["start"])
    ev = ev[ev.days >= 3]
    idx_of = {d: i for i, d in enumerate(dates)}
    lags = np.arange(-10, 11)
    lag_vars = ["tmax", "z500", "sm1", "sm3", "lh", "sh"]
    L = {v: [] for v in lag_vars}
    for s in ev.start:
        i0 = idx_of.get(pd.Timestamp(s))
        if i0 is None:
            continue
        for v in lag_vars:
            row = np.full(len(lags), np.nan)
            for k, lg in enumerate(lags):
                j = i0 + lg
                if 0 <= j < len(dates) and seasons[j] == seasons[i0] and abs((dates[j] - dates[i0]).days - lg) == 0:
                    row[k] = sa[v][j]
            L[v].append(row)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.2))
    stats["lag_composite"] = {}
    for a, v in zip(ax.ravel(), lag_vars):
        M = np.array(L[v])
        mu, se = np.nanmean(M, 0), np.nanstd(M, 0) / np.sqrt(np.sum(~np.isnan(M), 0))
        colr = COL["coupled"] if v in ("tmax", "z500", "sh") else "#1f8a70"
        a.fill_between(lags, mu - 2 * se, mu + 2 * se, color=colr, alpha=0.2, linewidth=0)
        a.plot(lags, mu, color=colr, linewidth=2)
        a.axhline(0, color=MUTED, linewidth=0.8)
        a.axvline(0, color=INK, linewidth=0.8, linestyle=":")
        a.set(title=NICE[v], xlabel="Days relative to heatwave start", ylabel=f"anomaly ({UNITS[v][1]})")
        stats["lag_composite"][v] = {"day-10": round(float(mu[0]), 4), "day0": round(float(mu[10]), 4),
                                     "day+5": round(float(mu[15]), 4), "day+10": round(float(mu[20]), 4)}
    fig.suptitle(f"South-Africa mean anomalies before, during and after {len(L['tmax'])} heatwave events "
                 "(mean ± 2 standard errors)", y=0.99)
    fig.tight_layout()
    save(fig, out, "fig_x03_lag_composite.png")

    # ---- x04: soil moisture vs heatwaves ------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    x, y = sa["sm1"], sa["tmax"]
    r = np.corrcoef(x, y)[0, 1]
    ax[0].scatter(x[~national], y[~national], s=4, color=COL["atm"], alpha=0.25, label="other days")
    ax[0].scatter(x[national], y[national], s=8, color=COL["coupled"], alpha=0.8, label="national heatwave days")
    p = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax[0].plot(xs, np.polyval(p, xs), color=INK, linewidth=1.5)
    ax[0].set(title=f"(a) Daily South-Africa mean anomalies (r = {r:.2f})",
              xlabel="Soil moisture 0–7 cm anomaly (m³ m⁻³)", ylabel="Tmax anomaly (°C)")
    ax[0].legend(markerscale=2)
    # per grid cell: heatwave probability by soil-moisture decile, same day and 5 days earlier
    reg_idx = np.where(region.ravel())[0]
    smc = A["sm1"].reshape(len(dates), -1)[:, reg_idx]
    hwc = hw.reshape(len(dates), -1)[:, reg_idx]
    same_season5 = np.r_[np.zeros(5, bool), seasons[5:] == seasons[:-5]]
    bins = np.nanpercentile(smc, np.arange(0, 101, 10))
    res = {}
    for lag, lab, colr in [(0, "same day", COL["coupled"]), (5, "5 days earlier", COL["atm"])]:
        if lag == 0:
            s_, h_ = smc.ravel(), hwc.ravel()
        else:
            s_, h_ = smc[:-lag][same_season5[lag:]].ravel(), hwc[lag:][same_season5[lag:]].ravel()
        d = np.clip(np.digitize(s_, bins[1:-1]), 0, 9)
        prob = np.array([h_[d == k].mean() * 100 for k in range(10)])
        res[lab] = prob
        ax[1].plot(np.arange(1, 11), prob, marker="o", color=colr, linewidth=2, label=f"soil moisture {lab}")
    ax[1].set(title="(b) Chance that a grid cell is in a heatwave", xticks=range(1, 11),
              xlabel="Soil-moisture anomaly decile (1 = driest 10 %, 10 = wettest 10 %)",
              ylabel="heatwave days (%)")
    ax[1].legend()
    save(fig, out, "fig_x04_soil_moisture_vs_heatwaves.png")
    stats["sm_tmax_r_sa_mean"] = round(float(r), 3)
    stats["hw_prob_by_sm_decile_same_day"] = [round(float(v), 2) for v in res["same day"]]
    stats["hw_prob_by_sm_decile_5days_before"] = [round(float(v), 2) for v in res["5 days earlier"]]

    # ---- x05: event statistics ----------------------------------------------
    ev_all = pd.read_csv(os.path.join(cfg["paths"]["output_dir"], "explore", "heatwave_events.csv"),
                         parse_dates=["start", "peak_day"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].hist(ev_all.days, bins=np.arange(0.5, ev_all.days.max() + 1.5), color=COL["coupled"], edgecolor="white")
    ax[0].set(title="(a) Event length", xlabel="days", ylabel="number of events")
    cnt = ev_all.start.dt.month.value_counts()
    ax[1].bar([MNAME[m] for m in MONTHS], [cnt.get(m, 0) for m in MONTHS], color=COL["coupled"])
    ax[1].set(title="(b) Month in which events start", ylabel="number of events")
    ax[2].scatter(ev_all.days, ev_all.peak_area_pct, s=18 + ev_all.severity / 4, color=COL["atm"], alpha=0.6)
    for _, e in ev_all.nlargest(4, "severity").iterrows():
        ax[2].annotate(e.start.strftime("%b %Y"), (e.days, e.peak_area_pct), fontsize=8,
                       xytext=(4, 2), textcoords="offset points")
    ax[2].set(title="(c) Length vs peak area (size = severity)", xlabel="days", ylabel="peak area (% of SA)")
    fig.tight_layout()
    save(fig, out, "fig_x05_event_statistics.png")
    stats["events_start_month"] = {MNAME[m]: int(cnt.get(m, 0)) for m in MONTHS}

    # ---- x06: season-mean anomalies -----------------------------------------
    us = np.unique(seasons)
    t_s = np.array([sa["tmax"][seasons == s].mean() for s in us])
    m_s = np.array([sa["sm1"][seasons == s].mean() for s in us])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for a, val, name, unit in [(ax[0], t_s, "Tmax", "°C"), (ax[1], m_s, "Soil moisture 0–7 cm", "m³ m⁻³")]:
        cols = [COL["coupled"] if v > 0 else COL["atm"] for v in val]
        if name != "Tmax":
            cols = ["#1f8a70" if v > 0 else "#a0522d" for v in val]
        a.bar(us, val, color=cols)
        p = np.polyfit(us, val, 1)
        a.plot(us, np.polyval(p, us), color=INK, linewidth=1.5,
               label=f"trend {p[0] * 10:+.3f} {unit} per decade")
        a.axhline(0, color=MUTED, linewidth=0.8)
        a.axvspan(2014.5, 2022.5, color="#e1e0d9", alpha=0.5, zorder=0)
        a.set(ylabel=f"anomaly ({unit})", title=f"Season-mean {name} anomaly over South Africa (Oct–Mar)")
        a.legend(loc="upper left")
        stats[f"season_trend_{name.split()[0].lower()}_per_decade"] = round(float(p[0] * 10), 4)
    ax[1].set_xticks(us[::2])
    ax[1].set_xticklabels([f"{s}/{(s + 1) % 100:02d}" for s in us[::2]], rotation=45)
    ax[0].text(2018.5, ax[0].get_ylim()[1] * 0.85, "validation + test", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig_x06_season_anomalies.png")

    # ---- x07: peak day of the largest event ---------------------------------
    pk = ev_all.loc[ev_all.severity.idxmax(), "peak_day"]
    i = idx_of[pd.Timestamp(pk)]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    im = mapax(ax[0], store, region, tmax_raw[i], "YlOrRd", 20, 44, "(a) Tmax (°C)")
    fig.colorbar(im, ax=ax[0], shrink=0.8)
    im = mapax(ax[1], store, region, A["tmax"][i], "RdBu_r", -10, 10, "(b) Tmax anomaly (°C)")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    im = mapax(ax[2], store, region, np.where(region, hw[i].astype(float), np.nan), "Reds", 0, 1.3,
               f"(c) Heatwave cells ({area[i]:.0f} % of SA)")
    lim = sym(A["sm1"][i][store.land.astype(bool)])
    im = mapax(ax[3], store, region, A["sm1"][i], "BrBG", -lim, lim, "(d) Soil-moisture anomaly")
    fig.colorbar(im, ax=ax[3], shrink=0.8)
    fig.suptitle(f"Peak day of the largest heatwave event in the record: {pd.Timestamp(pk).date()}", y=1.03)
    save(fig, out, "fig_x07_peak_day_largest_event.png")
    stats["largest_event_peak"] = dict(date=str(pd.Timestamp(pk).date()),
                                       area_pct=round(float(area[i]), 1),
                                       max_tmax_c=round(float(tmax_raw[i][region].max()), 1),
                                       sa_mean_tmax_anom=round(float(A["tmax"][i][region].mean()), 2),
                                       sa_mean_sm1_anom=round(float(A["sm1"][i][region].mean()), 4))
    return thr, tmax_raw, hw


# ==========================================================================
# Part B — trained models
# ==========================================================================
def part_b(store, cfg, clim, region, out, stats, thr, tmax_raw, hw):
    from hw.train import load, run_name
    print("Part B: running the four trained models on the test seasons")
    device = pick_device()
    K = cfg["evaluation"]["lead_days"]
    starts = store.valid_starts(cfg["period"]["test_seasons"], K)
    tgt = starts[:, None] + np.arange(1, K + 1)[None]
    obs_n = observed(store, starts, K)
    obs = physical(obs_n, store, starts, K, clim, anomaly=True)
    clim_tmax = physical({"tmax": obs_n["tmax"]}, store, starts, K, clim, anomaly=False)["tmax"] - obs["tmax"]
    case_j = int(np.where(store.dates[starts] == pd.Timestamp("2019-11-25"))[0][0])
    obs_area = hw[tgt][:, :, region].mean(-1) * 100

    R, SAM, CASE, AREA = {}, {}, {}, {}
    for mtype, ltype in MODELS:
        name = run_name(mtype, ltype)
        print("  forecasting with", name)
        model, ck = load(os.path.join(cfg["paths"]["checkpoint_dir"], f"{name}_best.pt"),
                         cfg, store.land, device)
        pred = physical(forecast(model, ck["step_cap"], store, starts, K, device), store, starts, K, clim)
        for v in pred:
            pred[v] -= (pred[v] - obs[v]).mean(0)[None]
        R[name] = {v: np.sqrt(((pred[v] - obs[v]) ** 2).mean(0)) for v in ("tmax", "lh", "sh")}
        SAM[name] = pred["tmax"][:, :, region].mean(-1)
        CASE[name] = {v: pred[v][case_j].copy() for v in ("tmax", "sm1") if v in pred}
        fc_raw = pred["tmax"] + clim_tmax - 273.15
        fl_area = np.zeros((len(starts), K))
        for j, i in enumerate(starts):
            hist = [k for k in range(i - 2, i + 1) if k >= 0 and season_of(store.dates[k]) == season_of(store.dates[i])]
            seq = np.concatenate([tmax_raw[hist], fc_raw[j]], 0)
            fl = heatwave_flags(seq >= thr, cfg["evaluation"]["heatwave_min_days"])[len(hist):]
            fl_area[j] = fl[:, region].mean(-1) * 100
        AREA[name] = fl_area
        del pred, model

    # ---- x08/x09: Tmax RMSE maps --------------------------------------------
    stats["pct_cells_coupled_better"] = {}
    for ltype, fname in [("single", "fig_x08_tmax_rmse_maps_single.png"),
                         ("multi", "fig_x09_tmax_rmse_maps_multi.png")]:
        a_, c_ = R[f"atm_{ltype}"]["tmax"], R[f"coupled_{ltype}"]["tmax"]
        fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
        for row, t in enumerate([0, K - 1]):
            vmax = float(np.nanpercentile(np.r_[a_[t][region], c_[t][region]], 99))
            im = mapax(ax[row, 0], store, region, a_[t], "magma_r", 0, vmax, f"ATM, day {t + 1}")
            mapax(ax[row, 1], store, region, c_[t], "magma_r", 0, vmax, f"Coupled, day {t + 1}")
            fig.colorbar(im, ax=ax[row, :2], shrink=0.8, label="RMSE (°C)")
            d = c_[t] - a_[t]
            lim = sym(d[region])
            better = float((d[region] < 0).mean() * 100)
            im2 = mapax(ax[row, 2], store, region, d, "RdBu_r", -lim, lim,
                        f"Coupled − ATM\n(blue = coupled better: {better:.0f} % of SA)")
            fig.colorbar(im2, ax=ax[row, 2], shrink=0.8, label="ΔRMSE (°C)")
            stats["pct_cells_coupled_better"][f"tmax_{ltype}_day{t + 1}"] = round(better, 1)
        fig.suptitle(f"Tmax forecast error per grid cell, all test days, {ltype}-step models", y=0.99)
        save(fig, out, fname)

    # ---- x10: latent / sensible heat flux improvement maps ------------------
    fig, ax = plt.subplots(2, 4, figsize=(16, 6.6))
    for col, (ltype, t) in enumerate([("single", 0), ("single", K - 1), ("multi", 0), ("multi", K - 1)]):
        for row, v in enumerate(["lh", "sh"]):
            a_, c_ = R[f"atm_{ltype}"][v][t], R[f"coupled_{ltype}"][v][t]
            ss = (1 - c_ / a_) * 100
            better = float((ss[region] > 0).mean() * 100)
            im = mapax(ax[row, col], store, region, ss, "RdBu", -25, 25,
                       f"{v.upper()}, {ltype}, day {t + 1}\n{better:.0f} % of SA better")
            stats["pct_cells_coupled_better"][f"{v}_{ltype}_day{t + 1}"] = round(better, 1)
    fig.colorbar(im, ax=ax, shrink=0.7, label="RMSE skill score of coupled vs ATM (%), blue = coupled better")
    fig.suptitle("Where do the soil variables improve the surface heat-flux forecast? (LH = latent, SH = sensible)",
                 y=0.99)
    save(fig, out, "fig_x10_heat_flux_skill_maps.png")

    # ---- x11: case-study Tmax anomaly maps ----------------------------------
    leads = [0, 2, 4, 6]
    rows = [("ERA5", obs["tmax"][case_j]), ("ATM, multi-step", CASE["atm_multi"]["tmax"]),
            ("Coupled, multi-step", CASE["coupled_multi"]["tmax"]),
            ("Coupled, single-step", CASE["coupled_single"]["tmax"])]
    fig, ax = plt.subplots(len(rows), 4, figsize=(14, 11))
    for r_, (lab, f) in enumerate(rows):
        for c_, t in enumerate(leads):
            im = mapax(ax[r_, c_], store, region, f[t], "RdBu_r", -10, 10,
                       f"day {t + 1} ({store.dates[tgt[case_j, t]].strftime('%d %b')})" if r_ == 0 else "")
            if c_ == 0:
                ax[r_, c_].set_ylabel(lab, fontsize=10, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Tmax anomaly (°C)")
    fig.suptitle("Case study: Tmax anomaly forecasts started on 25 November 2019", y=0.995)
    save(fig, out, "fig_x11_case_study_tmax_maps.png")

    # ---- x12: case-study soil-moisture maps ----------------------------------
    lim = 0.08
    rows = [("ERA5", obs["sm1"][case_j]), ("Coupled, multi-step", CASE["coupled_multi"]["sm1"]),
            ("Coupled, single-step", CASE["coupled_single"]["sm1"])]
    fig, ax = plt.subplots(3, 3, figsize=(11, 8.5))
    for r_, (lab, f) in enumerate(rows):
        for c_, t in enumerate([0, 3, 6]):
            im = mapax(ax[r_, c_], store, region, f[t], "BrBG", -lim, lim, f"day {t + 1}" if r_ == 0 else "")
            if c_ == 0:
                ax[r_, c_].set_ylabel(lab, fontsize=10, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Soil moisture 0–7 cm anomaly (m³ m⁻³)")
    fig.suptitle("Case study: soil-moisture anomaly forecasts started on 25 November 2019", y=0.995)
    save(fig, out, "fig_x12_case_study_soil_maps.png")
    stats["case_sm1_anom_sa_mean"] = {lab: [round(float(f[t][region].mean()), 4) for t in range(K)]
                                       for lab, f in rows}

    # ---- x13: forecast vs observed scatter -----------------------------------
    o = obs["tmax"][:, :, region].mean(-1)
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    stats["sa_mean_tmax_corr"] = {}
    for r_, ltype in enumerate(["single", "multi"]):
        for c_, t in enumerate([0, K - 1]):
            a = ax[r_, c_]
            for m in ["atm", "coupled"]:
                n = f"{m}_{ltype}"
                rr = np.corrcoef(SAM[n][:, t], o[:, t])[0, 1]
                a.scatter(o[:, t], SAM[n][:, t], s=5, alpha=0.4, color=COL[m], label=f"{LABEL[n]} (r = {rr:.2f})")
                stats["sa_mean_tmax_corr"][f"{n}_day{t + 1}"] = round(float(rr), 3)
            lo_, hi_ = o[:, t].min(), o[:, t].max()
            a.plot([lo_, hi_], [lo_, hi_], color=INK, linewidth=1)
            a.set(title=f"{ltype}-step, day {t + 1}", xlabel="observed Tmax anomaly (°C)",
                  ylabel="forecast Tmax anomaly (°C)")
            a.legend(markerscale=3, fontsize=8)
    fig.suptitle("South-Africa mean Tmax anomaly: forecast vs ERA5, all 1,051 test forecasts", y=0.995)
    fig.tight_layout()
    save(fig, out, "fig_x13_forecast_vs_observed_scatter.png")

    # ---- x14: heatwave area through two test seasons --------------------------
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5))
    for a, s in zip(ax, [2018, 2019]):
        sel = np.array([season_of(store.dates[i]) == s for i in starts])
        for t, ls in [(0, "-"), (2, (0, (4, 3)))]:
            d = store.dates[tgt[sel, t]]
            if t == 0:
                a.fill_between(d, obs_area[sel, t], color="#c3c2b7", alpha=0.7, label="ERA5 (observed)")
            for n in ["atm_single", "coupled_single"]:
                a.plot(d, AREA[n][sel, t], color=COL[n.split("_")[0]], linestyle=ls, linewidth=1.4,
                       label=f"{LABEL[n]}, day {t + 1}")
        a.set(title=f"Season {s}/{(s + 1) % 100:02d}", ylabel="% of SA in heatwave")
        a.legend(fontsize=7, ncol=5, loc="upper left")
    fig.suptitle("Observed and forecast heatwave area through two test seasons", y=0.995)
    fig.tight_layout()
    save(fig, out, "fig_x14_heatwave_area_timeseries.png")


# ==========================================================================
# Part C — from the CSV files of 04_evaluate.py
# ==========================================================================
def part_c(cfg, out, stats):
    print("Part C: extra views of the evaluation scores")
    od = cfg["paths"]["output_dir"]
    df = pd.read_csv(os.path.join(od, "all_variables_skill.csv"))
    ev = pd.read_csv(os.path.join(od, "heatwave_events_POD_FAR_CSI.csv"))
    names = ["atm_single", "coupled_single", "atm_multi", "coupled_multi"]
    vars_ = ["tmax", "tmin", "t2m", "lh", "sh", "z500", "sm1"]
    nice = {"tmax": "Tmax", "tmin": "Tmin", "t2m": "T2m", "lh": "Latent heat flux",
            "sh": "Sensible heat flux", "z500": "Z500", "sm1": "Soil moisture 0–7 cm (coupled only)"}

    # ---- x15: ACC vs lead per variable ---------------------------------------
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.6))
    for a, v in zip(ax.ravel(), vars_):
        for n in names:
            d = df[(df.model == n) & (df.variable == v)]
            if len(d):
                a.plot(d.lead, d.ACC, **plots._style(n))
        a.set(title=nice[v], xlabel="lead (days)", ylabel="ACC", ylim=(0, 1))
    ax.ravel()[-1].axis("off")
    h, lab = ax[0, 0].get_legend_handles_labels()
    ax.ravel()[-1].legend(h, lab, loc="center")
    fig.suptitle("Anomaly correlation of every forecast variable, South Africa, all test days", y=0.99)
    fig.tight_layout()
    save(fig, out, "fig_x15_acc_all_variables.png")

    # ---- x16: hits / misses / false alarms ----------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for a, n in zip(ax, names):
        d = ev[ev.model == n]
        a.bar(d.lead, d.hits, color="#1f8a70", label="hits")
        a.bar(d.lead, d.misses, bottom=d.hits, color="#c3c2b7", label="misses")
        a.bar(d.lead, d.false_alarms, bottom=d.hits + d.misses, color=COL["coupled"], label="false alarms")
        a.set(title=LABEL[n], xlabel="lead (days)")
    ax[0].set_ylabel("grid-cell-days")
    ax[0].legend()
    fig.suptitle("Heatwave warnings: hits, misses and false alarms (SAWS definition)", y=1.02)
    save(fig, out, "fig_x16_hits_misses_false_alarms.png")

    # ---- x17: relative RMSE improvement heatmap -------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    stats["rmse_improvement_pct"] = {}
    for a, ltype in zip(ax, ["single", "multi"]):
        rows = []
        for v in ["tmax", "tmin", "t2m", "lh", "sh", "z500"]:
            A_ = df[(df.model == f"atm_{ltype}") & (df.variable == v)].set_index("lead").RMSE
            C_ = df[(df.model == f"coupled_{ltype}") & (df.variable == v)].set_index("lead").RMSE
            rows.append(((1 - C_ / A_) * 100).values)
        M = np.array(rows)
        im = a.imshow(M, cmap="RdBu", vmin=-12, vmax=12, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                a.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7)
        a.set(xticks=range(7), xticklabels=range(1, 8), yticks=range(6),
              yticklabels=["Tmax", "Tmin", "T2m", "LH", "SH", "Z500"], xlabel="lead (days)",
              title=f"{ltype}-step: coupled vs ATM, RMSE improvement (%)")
        a.grid(False)
        stats["rmse_improvement_pct"][ltype] = {v: [round(float(x), 1) for x in row]
                                                for v, row in zip(["tmax", "tmin", "t2m", "lh", "sh", "z500"], M)}
    fig.colorbar(im, ax=ax, shrink=0.9, label="% (blue = coupled better)")
    save(fig, out, "fig_x17_rmse_improvement_heatmap.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = Store(cfg["paths"]["processed_dir"])
    clim = store.load_clim()
    region = south_africa_mask(store, cfg)
    out = os.path.join(cfg["paths"]["output_dir"], "extra")
    os.makedirs(out, exist_ok=True)
    stats = {}
    thr, tmax_raw, hw = part_a(store, cfg, clim, region, out, stats)
    part_c(cfg, out, stats)
    if not args.data_only:
        part_b(store, cfg, clim, region, out, stats, thr, tmax_raw, hw)
    with open(os.path.join(out, "extra_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(f"\nall figures in {out}/")


if __name__ == "__main__":
    main()
