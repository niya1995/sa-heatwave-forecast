"""Evaluation on the test seasons, following the paper's Methods ("Evaluation")
plus event-based scores for the SAWS heatwave definition.

SAWS definition (applied per ERA5 grid cell):
    a heatwave day is a day that belongs to a run of >= 3 consecutive days with
    Tmax >= (mean Tmax of the hottest month) + 5 °C.
The "hottest month" climatology is computed from the TRAINING seasons only.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from .data import Store
from .train import load, run_name
from .utils import in_range, pick_device, season_day, season_of
from .variables import ANOM, IDX

EVAL_VARS = ["tmax", "tmin", "t2m", "lh", "sh", "sm1", "z500"]
MODELS = [("atm", "single"), ("coupled", "single"), ("atm", "multi"), ("coupled", "multi")]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def south_africa_mask(store, cfg):
    land = store.land.astype(bool)
    try:
        import regionmask
        countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
        m = countries.mask(store.lon, store.lat)
        idx = [i for i, n in zip(countries.numbers, countries.names) if n in ("South Africa", "Lesotho")]
        mask = np.isin(m.values, idx) & land
        if mask.sum() > 50:
            print(f"  evaluation region: South Africa + Lesotho (regionmask), {mask.sum()} land cells")
            return mask
    except Exception as e:  # noqa: BLE001
        print(f"  regionmask unavailable ({type(e).__name__}); using the fallback box")
    n, w, s, e = cfg["evaluation"]["fallback_box"]
    la, lo = np.meshgrid(store.lat, store.lon, indexing="ij")
    mask = (la <= n) & (la >= s) & (lo >= w) & (lo <= e) & land
    print(f"  evaluation region: fallback box, {mask.sum()} land cells")
    return mask


def to_physical(norm, ch, dates, store, clim, anomaly=True):
    """Normalized values of channel `ch` -> physical anomaly (or raw) values.

    norm: (..., N, H, W) with `dates` of length N along the second-to-last-two axis.
    """
    c = IDX[ch]
    phys = norm * store.std[c] + store.mean[c]
    sd = np.array([season_day(d) for d in dates])
    if ANOM[c]:
        return phys if anomaly else phys + clim[sd, c]
    return phys - clim[sd, c] if anomaly else phys


def heatwave_flags(exceed, min_days):
    """exceed: (T, H, W) bool along consecutive days -> True on days inside runs >= min_days."""
    T = exceed.shape[0]
    flags = np.zeros_like(exceed)
    run = np.zeros(exceed.shape[1:], int)
    for t in range(T):
        run = np.where(exceed[t], run + 1, 0)
        full = run >= min_days
        # mark the current day and the previous (min_days-1) days of the run
        for k in range(min_days):
            if t - k >= 0:
                flags[t - k] |= full
    return flags


def saws_threshold(store, cfg, clim):
    """Mean Tmax (°C) of the hottest calendar month in the training seasons, + 5 °C."""
    train = cfg["period"]["train_seasons"]
    c = IDX["tmax"]
    sums, cnts = {}, {}
    for i, d in enumerate(store.dates):
        if not in_range(season_of(d), train):
            continue
        x = store.arr[i, c] * store.std[c] + store.mean[c] + clim[season_day(d), c] - 273.15
        sums[d.month] = sums.get(d.month, 0) + x
        cnts[d.month] = cnts.get(d.month, 0) + 1
    monthly = np.stack([sums[m] / cnts[m] for m in sorted(sums)])
    return monthly.max(0) + cfg["evaluation"]["heatwave_excess_c"], monthly


def p90_threshold(store, cfg, clim):
    """Paper-style definition: 90th percentile of Tmax per grid cell (training seasons)."""
    train = cfg["period"]["train_seasons"]
    c = IDX["tmax"]
    idx = [i for i, d in enumerate(store.dates) if in_range(season_of(d), train)]
    x = np.stack([store.arr[i, c] for i in idx[::2]])   # every 2nd day is plenty for a percentile
    sd = np.array([season_day(store.dates[i]) for i in idx[::2]])
    raw = x * store.std[c] + store.mean[c] + clim[sd, c] - 273.15
    return np.percentile(raw, 90, axis=0)


# --------------------------------------------------------------------------
# forecasts
# --------------------------------------------------------------------------
@torch.no_grad()
def forecast(model, step_cap, store, starts, K, device, batch=16):
    """Run K-day autoregressive forecasts from every start index.

    Returns normalized predictions for EVAL_VARS: dict var -> (I, K, H, W).
    """
    in_idx = [IDX[n] for n in model.in_names]
    keep = {v: model.out_names.index(v) for v in EVAL_VARS if v in model.out_names}
    I = len(starts)
    H, W = store.arr.shape[-2:]
    out = {v: np.empty((I, K, H, W), np.float32) for v in keep}
    for b0 in range(0, I, batch):
        sl = starts[b0:b0 + batch]
        x = torch.from_numpy(np.stack([store.arr[i, in_idx] for i in sl])).to(device)
        for t in range(K):
            lead = torch.full((len(sl),), min(t + 1, step_cap), device=device)
            y = model(x, lead)
            yc = y.cpu().numpy()
            for v, j in keep.items():
                out[v][b0:b0 + len(sl), t] = yc[:, j]
            x = model.next_input(y)
    return out


def observed(store, starts, K):
    out = {}
    for v in EVAL_VARS:
        c = IDX[v]
        out[v] = np.stack([np.asarray(store.arr[i + 1:i + K + 1, c]) for i in starts])
    return out


def physical(arrs, store, starts, K, clim, anomaly=True):
    res = {}
    for v, a in arrs.items():
        p = np.empty_like(a)
        for t in range(K):
            dates = [store.dates[i + t + 1] for i in starts]
            p[:, t] = to_physical(a[:, t], v, dates, store, clim, anomaly)
        res[v] = p
    return res


# --------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------
def acc_rmse(pred, obs, mask):
    """Paper Eq. (2) and (3) over points where mask is True. pred/obs: (I, H, W)."""
    p, o = pred[mask], obs[mask]
    if p.size == 0:
        return np.nan, np.nan
    acc = (p * o).sum() / (np.sqrt((p ** 2).sum()) * np.sqrt((o ** 2).sum()) + 1e-12)
    rmse = np.sqrt(((p - o) ** 2).mean())
    return float(acc), float(rmse)


def contingency(fc, ob, region):
    f, o = fc[:, region], ob[:, region]
    hits = int((f & o).sum())
    miss = int((~f & o).sum())
    fa = int((f & ~o).sum())
    pod = hits / (hits + miss) if hits + miss else np.nan
    far = fa / (hits + fa) if hits + fa else np.nan
    csi = hits / (hits + miss + fa) if hits + miss + fa else np.nan
    return dict(hits=hits, misses=miss, false_alarms=fa, POD=pod, FAR=far, CSI=csi)


def correlation_map(a, b):
    """Pearson correlation per grid cell over axis 0."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)


def run(cfg):
    from . import plots
    device = pick_device()
    store = Store(cfg["paths"]["processed_dir"])
    clim = store.load_clim()
    K = cfg["evaluation"]["lead_days"]
    out_dir = cfg["paths"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    region = south_africa_mask(store, cfg)
    min_days = cfg["evaluation"]["heatwave_min_days"]

    print("computing heatwave thresholds from training seasons")
    thr, monthly_tmax = saws_threshold(store, cfg, clim)
    p90 = p90_threshold(store, cfg, clim)

    # observed Tmax (°C) and SAWS flags for every day of the record, season by season
    c = IDX["tmax"]
    tmax_all = np.empty((len(store.dates),) + store.land.shape, np.float32)
    for i, d in enumerate(store.dates):
        tmax_all[i] = (store.arr[i, c] * store.std[c] + store.mean[c]
                       + clim[season_day(d), c] - 273.15)
    hw_all = np.zeros(tmax_all.shape, bool)
    seasons = np.array([season_of(d) for d in store.dates])
    for s in np.unique(seasons):
        ii = np.where(seasons == s)[0]
        hw_all[ii] = heatwave_flags(tmax_all[ii] >= thr, min_days)

    starts = store.valid_starts(cfg["period"]["test_seasons"], K)
    print(f"test forecasts: {len(starts)} start dates x {K} days")
    tgt = starts[:, None] + np.arange(1, K + 1)[None]            # (I, K) target day index
    hw_obs = hw_all[tgt]                                         # (I, K, H, W)
    p90_obs = tmax_all[tgt] >= p90

    obs_n = observed(store, starts, K)
    obs = physical(obs_n, store, starts, K, clim, anomaly=True)
    obs_raw = physical({v: obs_n[v] for v in ["tmax", "tmin", "lh", "sh", "sm1", "z500"]},
                       store, starts, K, clim, anomaly=False)

    bias_from = cfg["evaluation"]["bias_correction_from"]
    if bias_from == "val":
        vstarts = store.valid_starts(cfg["period"]["val_seasons"], K)
        vobs = physical(observed(store, vstarts, K), store, vstarts, K, clim)

    n_hw = int(hw_obs[:, :, region].sum())
    print(f"SAWS heatwave grid-cell-days in the test set (South Africa): {n_hw}")
    if n_hw < 500:
        print("  WARNING: few SAWS heatwave cases on the 0.5° grid; heatwave scores will be noisy."
              " The p90 definition is reported as well.")

    rows, events, overall, coupling, preds_tmax = [], [], [], {}, {}
    case_series = {}
    for mtype, ltype in MODELS:
        name = run_name(mtype, ltype)
        path = os.path.join(cfg["paths"]["checkpoint_dir"], f"{name}_best.pt")
        if not os.path.exists(path):
            print(f"  skipping {name}: no checkpoint")
            continue
        print(f"evaluating {name}")
        model, ck = load(path, cfg, store.land, device)
        pred = physical(forecast(model, ck["step_cap"], store, starts, K, device),
                        store, starts, K, clim)
        # lead-time-specific mean bias removal (paper, Methods)
        if bias_from == "val":
            vp = physical(forecast(model, ck["step_cap"], store, vstarts, K, device),
                          store, vstarts, K, clim)
            bias = {v: (vp[v] - vobs[v]).mean(0) for v in pred}
        else:
            bias = {v: (pred[v] - obs[v]).mean(0) for v in pred}
        for v in pred:
            pred[v] = pred[v] - bias[v][None]

        for t in range(K):
            for defn, m in (("saws", hw_obs), ("p90", p90_obs)):
                mask = m[:, t] & region[None]
                a, r = acc_rmse(pred["tmax"][:, t], obs["tmax"][:, t], mask)
                rows.append(dict(model=name, definition=defn, lead=t + 1, ACC=a, RMSE=r,
                                 n=int(mask.sum())))
            allm = np.broadcast_to(region, pred["tmax"][:, t].shape)
            for v in pred:
                a, r = acc_rmse(pred[v][:, t], obs[v][:, t], allm)
                overall.append(dict(model=name, variable=v, lead=t + 1, ACC=a, RMSE=r))

        # event detection with the SAWS rule: 3 observed days before the forecast
        # start are known, so a run can begin before day 1
        fc_raw = pred["tmax"] + (obs_raw["tmax"] - obs["tmax"]) - 273.15   # + climatology, K -> °C
        fc_flags = np.zeros_like(hw_obs)
        for j, i in enumerate(starts):
            hist_idx = [k for k in range(i - 2, i + 1) if k >= 0 and season_of(store.dates[k]) == season_of(store.dates[i])]
            seq = np.concatenate([tmax_all[hist_idx], fc_raw[j]], 0)
            fl = heatwave_flags(seq >= thr, min_days)
            fc_flags[j] = fl[len(hist_idx):]
        for t in range(K):
            events.append(dict(model=name, lead=t + 1, **contingency(fc_flags[:, t], hw_obs[:, t], region)))

        if "sm1" in pred:
            coupling[name] = dict(sm_tmax=correlation_map(pred["sm1"][:, -1], pred["tmax"][:, -1]),
                                  sm_lh=correlation_map(pred["sm1"][:, -1], pred["lh"][:, -1]))
        preds_tmax[name] = pred["tmax"]
        case_series[name] = {v: pred[v] + (obs_raw[v] - obs[v]) for v in obs_raw if v in pred}
        del pred

    if not rows:
        raise SystemExit("No checkpoints found. Train the models first (03_train.py).")
    coupling["ERA5"] = dict(sm_tmax=correlation_map(obs["sm1"][:, -1], obs["tmax"][:, -1]),
                            sm_lh=correlation_map(obs["sm1"][:, -1], obs["lh"][:, -1]))

    df = pd.DataFrame(rows)
    df_ev = pd.DataFrame(events)
    df_all = pd.DataFrame(overall)
    df.to_csv(os.path.join(out_dir, "heatwave_skill.csv"), index=False)
    df_ev.to_csv(os.path.join(out_dir, "heatwave_events_POD_FAR_CSI.csv"), index=False)
    df_all.to_csv(os.path.join(out_dir, "all_variables_skill.csv"), index=False)

    # RMSE skill score of coupled vs ATM (paper Eq. 4)
    ss = []
    for ltype in ("single", "multi"):
        for defn in ("saws", "p90"):
            a = df[(df.model == f"atm_{ltype}") & (df.definition == defn)].set_index("lead")
            b = df[(df.model == f"coupled_{ltype}") & (df.definition == defn)].set_index("lead")
            if len(a) and len(b):
                for t in a.index:
                    ss.append(dict(loss=ltype, definition=defn, lead=t,
                                   skill_score_pct=(1 - b.RMSE[t] / a.RMSE[t]) * 100))
    df_ss = pd.DataFrame(ss)
    df_ss.to_csv(os.path.join(out_dir, "skill_score_coupled_vs_atm.csv"), index=False)

    # case study: start date with the largest observed heatwave area over the 7 days
    area = hw_obs[:, :, region].mean(-1).sum(1)
    j = int(np.argmax(area))
    case = dict(start=str(store.dates[starts[j]].date()),
                dates=[str(store.dates[i].date()) for i in tgt[j]])
    clim_series = {}
    for v in obs_raw:
        cc = IDX[v]
        sd = [season_day(store.dates[i]) for i in tgt[j]]
        vals = clim[sd, cc]
        clim_series[v] = vals
    plots.case_study(out_dir, case, region,
                     {"ERA5": {v: obs_raw[v][j] for v in obs_raw}},
                     {k: {v: s[v][j] for v in s} for k, s in case_series.items()},
                     clim_series)

    plots.skill_curves(out_dir, df, df_ss)
    plots.events(out_dir, df_ev)
    plots.variable_heatmap(out_dir, df_all)
    plots.coupling_maps(out_dir, coupling, store, region)
    plots.threshold_map(out_dir, thr, store, region)

    summary = dict(n_test_starts=int(len(starts)), saws_heatwave_cells_days=n_hw,
                   bias_correction_from=bias_from, case_study=case,
                   skill_score=df_ss.to_dict("records"))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print("\nRMSE (°C) on SAWS heatwave days, South Africa:")
    print(df[df.definition == "saws"].pivot(index="lead", columns="model", values="RMSE").round(2))
    if len(df_ss):
        print("\nSkill score coupled vs ATM (%), SAWS days:")
        print(df_ss[df_ss.definition == "saws"].pivot(index="lead", columns="loss",
                                                       values="skill_score_pct").round(1))
    print(f"\nall results in {out_dir}/")
