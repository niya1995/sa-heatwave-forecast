"""Heatwave detection scored on NATIONAL heatwave days instead of grid-cell days.

Reruns the forecasts exactly as hw/evaluate.py does (same checkpoints, bias removal,
SAWS flags with 3 observed days of history), then:
  - checks the grid-cell contingency against outputs/heatwave_events_POD_FAR_CSI.csv
  - scores per forecast day: a day is a national heatwave day when >= 5 % of the
    South Africa + Lesotho land cells are flagged (same rule as 05_explore_heatwaves.py).
Writes nothing inside the project; prints and saves a CSV to the path given as argv[1].
"""
import os, sys
import numpy as np
import pandas as pd

# Project root = two folders up from this file (outputs/extra/ -> project)
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(PROJ)
sys.path.insert(0, PROJ)
from hw.utils import load_config, pick_device, season_day, season_of  # noqa: E402
from hw.data import Store  # noqa: E402
from hw.train import load, run_name  # noqa: E402
from hw.variables import IDX  # noqa: E402
from hw import evaluate as ev  # noqa: E402

OUT = sys.argv[1]
AREA_PCT = 5.0

cfg = load_config("config.yaml")
device = pick_device()
store = Store(cfg["paths"]["processed_dir"])
clim = store.load_clim()
K = cfg["evaluation"]["lead_days"]
region = ev.south_africa_mask(store, cfg)
min_days = cfg["evaluation"]["heatwave_min_days"]
thr, _ = ev.saws_threshold(store, cfg, clim)

c = IDX["tmax"]
tmax_all = np.empty((len(store.dates),) + store.land.shape, np.float32)
for i, d in enumerate(store.dates):
    tmax_all[i] = store.arr[i, c] * store.std[c] + store.mean[c] + clim[season_day(d), c] - 273.15
hw_all = np.zeros(tmax_all.shape, bool)
seasons = np.array([season_of(d) for d in store.dates])
for s in np.unique(seasons):
    ii = np.where(seasons == s)[0]
    hw_all[ii] = ev.heatwave_flags(tmax_all[ii] >= thr, min_days)

starts = store.valid_starts(cfg["period"]["test_seasons"], K)
tgt = starts[:, None] + np.arange(1, K + 1)[None]
hw_obs = hw_all[tgt]
obs_n = ev.observed(store, starts, K)
obs = ev.physical(obs_n, store, starts, K, clim, anomaly=True)
obs_raw_tmax = ev.physical({"tmax": obs_n["tmax"]}, store, starts, K, clim, anomaly=False)["tmax"]
print(f"{len(starts)} test starts; national obs days per lead:",
      [(100 * hw_obs[:, t][:, region].mean(1) >= AREA_PCT).sum() for t in range(K)], flush=True)

ref = pd.read_csv(os.path.join(cfg["paths"]["output_dir"], "heatwave_events_POD_FAR_CSI.csv"))
rows = []
for mtype, ltype in ev.MODELS:
    name = run_name(mtype, ltype)
    model, ck = load(os.path.join(cfg["paths"]["checkpoint_dir"], f"{name}_best.pt"), cfg, store.land, device)
    pred = ev.physical(ev.forecast(model, ck["step_cap"], store, starts, K, device), store, starts, K, clim)
    pt = pred["tmax"] - (pred["tmax"] - obs["tmax"]).mean(0)[None]          # bias from test, as in config
    fc_raw = pt + (obs_raw_tmax - obs["tmax"]) - 273.15
    fc_flags = np.zeros_like(hw_obs)
    for j, i in enumerate(starts):
        hist = [k for k in range(i - 2, i + 1) if k >= 0 and season_of(store.dates[k]) == season_of(store.dates[i])]
        seq = np.concatenate([tmax_all[hist], fc_raw[j]], 0)
        fc_flags[j] = ev.heatwave_flags(seq >= thr, min_days)[len(hist):]
    for t in range(K):
        cell = ev.contingency(fc_flags[:, t], hw_obs[:, t], region)
        r = ref[(ref.model == name) & (ref.lead == t + 1)].iloc[0]
        match = (cell["hits"], cell["misses"], cell["false_alarms"]) == (r.hits, r.misses, r.false_alarms)
        o = 100 * hw_obs[:, t][:, region].mean(1) >= AREA_PCT
        f = 100 * fc_flags[:, t][:, region].mean(1) >= AREA_PCT
        h, m, fa, cn = int((f & o).sum()), int((~f & o).sum()), int((f & ~o).sum()), int((~f & ~o).sum())
        rows.append(dict(model=name, lead=t + 1, obs_days=int(o.sum()), hits=h, misses=m, false_alarms=fa,
                         correct_negatives=cn,
                         POD=h / (h + m) if h + m else np.nan, FAR=fa / (h + fa) if h + fa else np.nan,
                         CSI=h / (h + m + fa) if h + m + fa else np.nan, cell_counts_match_thesis=match))
        print(rows[-1], flush=True)
    del pred, pt, fc_raw, fc_flags

pd.DataFrame(rows).to_csv(OUT, index=False)
print("saved", OUT)
