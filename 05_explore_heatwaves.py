"""Step 5 (optional) — explore the REAL heatwaves in ERA5 (no models involved).

    python 05_explore_heatwaves.py               # default: a "national" heatwave day = >= 5 % of SA land in heatwave
    python 05_explore_heatwaves.py --area-pct 10 # stricter national definition

Answers, for South Africa + Lesotho, 1985/86 – 2022/23 (Oct–Mar):
  1. Which month is the hottest?                      -> fig_explore_1_monthly_tmax.png
  2. Where is which month the hottest?                -> fig_explore_2_hottest_month_map.png
  3. What is the SAWS heatwave threshold?             -> fig_explore_3_threshold_map.png
  4. Where do heatwaves happen most often?            -> fig_explore_4_heatwave_frequency_map.png
  5. How many heatwave days per season (trend)?       -> fig_explore_5_heatwaves_per_season.png
  6. In which months do heatwaves happen?             -> fig_explore_6_heatwaves_per_month.png
  7. When exactly (every day of every season)?        -> fig_explore_7_calendar.png
  8. List of all national heatwave events             -> heatwave_events.csv  (+ top 15 printed)
  9. How many events and heatwave days per season?    -> fig_explore_8_events_per_season.png

Everything is written to outputs/explore/.
The SAWS rule is the same as in 04_evaluate.py: Tmax >= (mean Tmax of the
hottest month, training seasons 1985–2014) + 5 °C for >= 3 consecutive days.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from hw.data import Store                                  # noqa: E402
from hw.evaluate import heatwave_flags, saws_threshold, south_africa_mask  # noqa: E402
from hw.utils import load_config, season_day, season_of    # noqa: E402
from hw.variables import IDX                               # noqa: E402

MONTHS = [10, 11, 12, 1, 2, 3]                              # season order Oct -> Mar
MNAME = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar"}


def real_tmax(store, clim):
    """Daily Tmax in °C for every day of the record: (n_days, H, W).

    norm.npy stores scaled anomalies; we undo the scaling (x * std + mean)
    and add back the normal value for that date (clim), then K -> °C.
    """
    c = IDX["tmax"]
    out = np.empty((len(store.dates),) + store.land.shape, np.float32)
    for i, d in enumerate(store.dates):
        out[i] = store.arr[i, c] * store.std[c] + store.mean[c] + clim[season_day(d), c] - 273.15
    return out


def find_events(dates, national, area_pct, sa_tmax):
    """Group consecutive national heatwave days into events."""
    rows, i = [], 0
    while i < len(dates):
        if not national[i]:
            i += 1
            continue
        j = i
        # extend while the next day is also a heatwave day AND really the next calendar day
        while j + 1 < len(dates) and national[j + 1] and (dates[j + 1] - dates[j]).days == 1:
            j += 1
        seg = slice(i, j + 1)
        peak = i + int(np.argmax(area_pct[seg]))
        rows.append(dict(start=dates[i].date(), end=dates[j].date(), days=j - i + 1,
                         season=f"{season_of(dates[i])}/{(season_of(dates[i]) + 1) % 100:02d}",
                         peak_day=dates[peak].date(),
                         peak_area_pct=round(float(area_pct[peak]), 1),
                         mean_area_pct=round(float(area_pct[seg].mean()), 1),
                         peak_sa_mean_tmax_c=round(float(sa_tmax[seg].max()), 1)))
        i = j + 1
    ev = pd.DataFrame(rows)
    if len(ev):
        # a simple "size" score: how many days x how much of the country
        ev["severity"] = (ev["days"] * ev["mean_area_pct"]).round(1)
    return ev


def map_axes(ax, store, region, field, cmap, norm=None, vmin=None, vmax=None, title=""):
    shown = np.where(region, field, np.nan)                 # hide everything outside SA
    im = ax.pcolormesh(store.lon, store.lat, shown, cmap=cmap, norm=norm,
                       vmin=None if norm else vmin, vmax=None if norm else vmax, shading="nearest")
    ax.contour(store.lon, store.lat, region.astype(float), levels=[0.5], colors="k", linewidths=0.8)
    ys, xs = np.where(region)
    ax.set_xlim(store.lon[xs.min()] - 1, store.lon[xs.max()] + 1)
    ax.set_ylim(store.lat[ys.max()] - 1, store.lat[ys.min()] + 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(title)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--area-pct", type=float, default=5.0,
                    help="a day counts as a national heatwave day if at least this %% of "
                         "South African land cells are in a SAWS heatwave")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = os.path.join(cfg["paths"]["output_dir"], "explore")
    os.makedirs(out, exist_ok=True)

    # ---------------------------------------------------------------- load
    store = Store(cfg["paths"]["processed_dir"])
    clim = store.load_clim()
    region = south_africa_mask(store, cfg)
    n_cells = int(region.sum())
    dates = store.dates
    months = np.array([d.month for d in dates])
    seasons = np.array([season_of(d) for d in dates])
    train = cfg["period"]["train_seasons"]

    print("reading Tmax for every day ...")
    tmax = real_tmax(store, clim)                                    # (days, H, W) °C
    sa_tmax = tmax[:, region].mean(1)                                # SA average per day

    # ------------------------------------------------- 1. hottest month
    print("computing the SAWS threshold (training seasons) ...")
    thr, monthly = saws_threshold(store, cfg, clim)                  # monthly: months 1,2,3,10,11,12
    m_order = sorted(MNAME)                                          # [1, 2, 3, 10, 11, 12]
    month_mean = {m: float(monthly[m_order.index(m)][region].mean()) for m in MONTHS}
    hottest = max(month_mean, key=month_mean.get)

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([MNAME[m] for m in MONTHS], [month_mean[m] for m in MONTHS],
                  color=["#eb6834" if m == hottest else "#9fb8d6" for m in MONTHS])
    for b, m in zip(bars, MONTHS):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{month_mean[m]:.1f}",
                ha="center", va="bottom", fontsize=9)
    lo = min(month_mean.values())
    ax.set_ylim(lo - 2, max(month_mean.values()) + 1)
    ax.set_ylabel("Mean daily Tmax (°C)")
    ax.set_title(f"Mean Tmax per month, South Africa, {train[0]}–{train[1]} seasons\n"
                 f"Hottest month: {MNAME[hottest]}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_1_monthly_tmax.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------- 2. hottest month per cell
    hot_idx = monthly.argmax(0)                                      # index into m_order
    hot_month = np.array(m_order)[hot_idx]
    pos = np.vectorize(lambda m: MONTHS.index(m))(hot_month).astype(float)
    cols = ["#c9ced6", "#1baf7a", "#eda100", "#eb6834", "#8e1b2b", "#6250d6"]   # Oct..Mar, clearly different
    fig, ax = plt.subplots(figsize=(7, 6))
    im = map_axes(ax, store, region, pos, ListedColormap(cols),
                  norm=BoundaryNorm(np.arange(-0.5, 6.5), 6), title="Hottest month at each grid cell")
    cb = fig.colorbar(im, ax=ax, ticks=range(6), shrink=0.7)
    cb.ax.set_yticklabels([MNAME[m] for m in MONTHS])
    share = {MNAME[m]: 100 * float((hot_month[region] == m).mean()) for m in MONTHS}
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_2_hottest_month_map.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------- 3. threshold map
    fig, ax = plt.subplots(figsize=(7, 6))
    im = map_axes(ax, store, region, thr, "YlOrRd", vmin=np.nanpercentile(thr[region], 2),
                  vmax=np.nanpercentile(thr[region], 98),
                  title="SAWS heatwave threshold (°C)\n= hottest-month mean Tmax + 5 °C")
    fig.colorbar(im, ax=ax, shrink=0.7, label="°C")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_3_threshold_map.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------- heatwave flags
    print("finding heatwave days (>= 3 days in a row above the threshold) ...")
    hw = np.zeros(tmax.shape, bool)
    for s in np.unique(seasons):                                     # never join two seasons
        ii = np.where(seasons == s)[0]
        hw[ii] = heatwave_flags(tmax[ii] >= thr, cfg["evaluation"]["heatwave_min_days"])
    area_pct = 100 * hw[:, region].mean(1)                           # % of SA in heatwave, per day
    national = area_pct >= a.area_pct

    # ------------------------------------------------- 4. frequency map
    n_seasons = len(np.unique(seasons))
    freq = hw.sum(0) / n_seasons                                     # heatwave days per season
    fig, ax = plt.subplots(figsize=(7, 6))
    im = map_axes(ax, store, region, freq, "Reds", vmin=0, vmax=np.nanpercentile(freq[region], 98),
                  title=f"Heatwave days per season (average, {n_seasons} seasons)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="days per season")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_4_heatwave_frequency_map.png"), dpi=150)
    plt.close(fig)

    # --------------------------------------------- 5. per season (+ trend)
    s_list = np.unique(seasons)
    per_season = np.array([hw[seasons == s][:, region].sum() / n_cells for s in s_list])
    nat_season = np.array([national[seasons == s].sum() for s in s_list])
    split_col = {}
    for s in s_list:
        p = cfg["period"]
        split_col[s] = ("#9fb8d6" if p["train_seasons"][0] <= s <= p["train_seasons"][1]
                        else "#f2b134" if p["val_seasons"][0] <= s <= p["val_seasons"][1] else "#eb6834")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(s_list, per_season, color=[split_col[s] for s in s_list])
    k, b0 = np.polyfit(s_list, per_season, 1)
    ax.plot(s_list, k * s_list + b0, "k--", lw=1.2, label=f"trend: {k * 10:+.1f} days per decade")
    for lab, c in (("training", "#9fb8d6"), ("validation", "#f2b134"), ("test", "#eb6834")):
        ax.bar([np.nan], [np.nan], color=c, label=lab)
    ax.set_xticks(s_list[::2])
    ax.set_xticklabels([f"{s}/{(s + 1) % 100:02d}" for s in s_list[::2]], rotation=60, fontsize=8)
    ax.set_ylabel("Heatwave days per grid cell")
    ax.set_title("How many heatwave days did an average place in South Africa have, per season?")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_5_heatwaves_per_season.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------- 6. per month
    per_month = {m: hw[months == m][:, region].sum() / n_cells / n_seasons for m in MONTHS}
    nat_month = {m: national[months == m].sum() for m in MONTHS}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([MNAME[m] for m in MONTHS], [per_month[m] for m in MONTHS], color="#d6604d")
    ax.set_ylabel("Heatwave days per grid cell per season")
    ax.set_title("In which month do heatwaves happen?")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_6_heatwaves_per_month.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------- 7. calendar heatmap
    grid = np.full((len(s_list), 182), np.nan)
    for i, d in enumerate(dates):
        grid[list(s_list).index(seasons[i]), season_day(d)] = area_pct[i]
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(grid, aspect="auto", cmap="hot_r", vmin=0, vmax=max(20, np.nanpercentile(grid, 99.5)),
                   interpolation="nearest")
    starts = [0, 31, 61, 92, 123, 151]                               # first day of Oct..Mar
    ax.set_xticks(starts)
    ax.set_xticklabels([MNAME[m] for m in MONTHS])
    ax.set_yticks(range(0, len(s_list), 2))
    ax.set_yticklabels([f"{s}/{(s + 1) % 100:02d}" for s in s_list[::2]], fontsize=8)
    ax.set_title("Share of South Africa in a SAWS heatwave, every day of every season")
    fig.colorbar(im, ax=ax, label="% of South African land in heatwave", shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_7_calendar.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------- 8. event list
    ev = find_events(dates, national, area_pct, sa_tmax)
    ev.to_csv(os.path.join(out, "heatwave_events.csv"), index=False)
    pd.DataFrame({"date": dates.date, "season": seasons, "sa_mean_tmax_c": sa_tmax.round(2),
                  "heatwave_area_pct": area_pct.round(2), "national_heatwave_day": national}
                 ).to_csv(os.path.join(out, "daily_heatwave_area.csv"), index=False)

    # ------------------------------- 9. number of events and heatwave days per season
    n_ev = np.array([(ev.start.map(season_of) == s).sum() for s in s_list])
    assert n_ev.sum() == len(ev) and nat_season.sum() == national.sum()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for a_, y, ttl, lab in ((axes[0], n_ev, f"(a) National heatwave events per season (total {n_ev.sum()})", "Events"),
                            (axes[1], nat_season, f"(b) National heatwave days per season (total {nat_season.sum()})", "Days")):
        a_.bar(s_list, y, width=0.78, color=[split_col[s] for s in s_list])
        for s, v in zip(s_list, y):
            a_.text(s, v + 0.015 * y.max(), str(int(v)), ha="center", va="bottom", fontsize=8, color="#444444")
        a_.set_title(ttl, loc="left", fontsize=11)
        a_.set_ylabel(lab)
        a_.set_ylim(0, 1.12 * y.max())
        a_.grid(axis="y", color="#e6e6e3", linewidth=0.8)
        a_.set_axisbelow(True)
        a_.spines[["top", "right"]].set_visible(False)
    for lab, c in (("training", "#9fb8d6"), ("validation", "#f2b134"), ("test", "#eb6834")):
        axes[0].bar([np.nan], [np.nan], color=c, label=lab)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[1].set_xticks(s_list[::2])
    axes[1].set_xticklabels([f"{s}/{(s + 1) % 100:02d}" for s in s_list[::2]], rotation=60, fontsize=8)
    axes[1].set_xlim(s_list[0] - 0.8, s_list[-1] + 0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_explore_8_events_per_season.png"), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------- print summary
    print("\n================ RESULTS ================")
    print(f"region: {n_cells} land grid cells (South Africa + Lesotho), {len(dates)} days, {n_seasons} seasons")
    print("\n1) Mean Tmax per month (training seasons):")
    for m in MONTHS:
        print(f"   {MNAME[m]}: {month_mean[m]:5.1f} °C" + ("   <- hottest" if m == hottest else ""))
    print("\n2) Share of South Africa where each month is the hottest:")
    for m, v in share.items():
        print(f"   {m}: {v:5.1f} %")
    print(f"\n3) SAWS threshold: {np.nanmean(thr[region]):.1f} °C on average "
          f"(range {np.nanmin(thr[region]):.1f} – {np.nanmax(thr[region]):.1f} °C)")
    print(f"\n4) Average place: {freq[region].mean():.1f} heatwave days per season "
          f"(most: {freq[region].max():.1f}, least: {freq[region].min():.1f})")
    print(f"\n5) Trend: {k * 10:+.2f} heatwave days per decade per grid cell")
    top_s = s_list[np.argsort(per_season)[::-1][:5]]
    print("   most heatwave-heavy seasons: " + ", ".join(f"{s}/{(s + 1) % 100:02d}" for s in top_s))
    print("\n6) Heatwave days per grid cell per season, by month:")
    for m in MONTHS:
        print(f"   {MNAME[m]}: {per_month[m]:4.2f}   (national heatwave days in total: {nat_month[m]})")
    print(f"\n7) National heatwave days (>= {a.area_pct:g} % of SA in heatwave): {national.sum()} "
          f"of {len(dates)} days ({100 * national.mean():.1f} %)")
    print(f"\n8) {len(ev)} national heatwave events. The 15 biggest (days x mean area):")
    if len(ev):
        cols_show = ["start", "end", "days", "peak_area_pct", "mean_area_pct", "peak_sa_mean_tmax_c", "severity"]
        print(ev.sort_values("severity", ascending=False).head(15)[cols_show].to_string(index=False))
    print(f"\nall figures and tables in {out}/")


if __name__ == "__main__":
    main()
