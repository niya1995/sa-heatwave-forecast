"""Thesis figures (static matplotlib PNGs, 200 dpi)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"atm": "#2a78d6", "coupled": "#eb6834"}          # validated categorical slots 1, 2
LS = {"single": (0, (4, 3)), "multi": "-"}               # dashed = single-step, solid = multi-step
LABEL = {"atm_single": "ATM, single-step", "coupled_single": "Coupled, single-step",
         "atm_multi": "ATM, multi-step", "coupled_multi": "Coupled, multi-step"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _style(name):
    m, l = name.split("_")
    return dict(color=COL[m], linestyle=LS[l], linewidth=2, marker="o", markersize=4,
                label=LABEL.get(name, name))


def skill_curves(out, df, df_ss):
    """Fig. 2 analogue: ACC, RMSE and RMSE skill score on heatwave days."""
    for defn, title in (("saws", "SAWS heatwave days"), ("p90", "Tmax > 90th percentile")):
        d = df[df.definition == defn]
        if d.empty:
            continue
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
        for name, g in d.groupby("model"):
            ax[0].plot(g.lead, g.ACC, **_style(name))
            ax[1].plot(g.lead, g.RMSE, **_style(name))
        ax[0].set(xlabel="Lead time (days)", ylabel="ACC", title="(a) Anomaly correlation")
        ax[1].set(xlabel="Lead time (days)", ylabel="RMSE (°C)", title="(b) RMSE of Tmax")
        s = df_ss[df_ss.definition == defn] if len(df_ss) else df_ss
        if len(s):
            w = 0.38
            for k, (ltype, off) in enumerate((("single", -w / 2), ("multi", w / 2))):
                g = s[s["loss"] == ltype]
                ax[2].bar(g.lead + off, g.skill_score_pct, width=w - 0.04,
                          color=COL["coupled"], alpha=0.45 if ltype == "single" else 1.0,
                          hatch="//" if ltype == "single" else None, edgecolor="white",
                          label=f"{ltype}-step")
            ax[2].axhline(0, color="#c3c2b7", linewidth=1)
            ax[2].legend()
        ax[2].set_xticks(range(1, 8))
        ax[2].set(xlabel="Lead time (days)", ylabel="Skill score (%)",
                  title="(c) Coupled vs ATM (RMSE-based)")
        ax[0].legend(fontsize=8)
        n = int(d.groupby("lead").n.first().mean())
        fig.suptitle(f"Forecast skill for Tmax on {title}, South Africa (≈{n} grid-cell-days per lead)",
                     color=INK, y=1.04)
        fig.savefig(os.path.join(out, f"fig_skill_{defn}.png"))
        plt.close(fig)


def events(out, df_ev):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for name, g in df_ev.groupby("model"):
        for a, k in zip(ax, ("POD", "FAR", "CSI")):
            a.plot(g.lead, g[k], **_style(name))
    ax[0].set(title="(a) Probability of detection ↑", ylabel="POD")
    ax[1].set(title="(b) False alarm ratio ↓", ylabel="FAR")
    ax[2].set(title="(c) Critical success index ↑", ylabel="CSI")
    for a in ax:
        a.set(xlabel="Lead time (days)", ylim=(0, 1))
    ax[0].legend(fontsize=8)
    fig.suptitle("Detection of SAWS heatwave days (≥3 days at ≥5 °C above hottest-month mean Tmax)",
                 color=INK, y=1.04)
    fig.savefig(os.path.join(out, "fig_events_saws.png"))
    plt.close(fig)


def variable_heatmap(out, df_all):
    """Fig. 4a/b analogue: ACC per variable and lead, and coupled − ATM differences."""
    for ltype in ("multi", "single"):
        c = df_all[df_all.model == f"coupled_{ltype}"]
        a = df_all[df_all.model == f"atm_{ltype}"]
        if c.empty:
            continue
        pc = c.pivot(index="variable", columns="lead", values="ACC")
        fig, ax = plt.subplots(1, 2 if len(a) else 1, figsize=(11, 3.4), squeeze=False)
        im = ax[0, 0].imshow(pc.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax[0, 0].set(yticks=range(len(pc)), yticklabels=pc.index, xticks=range(pc.shape[1]),
                     xticklabels=pc.columns, xlabel="Lead time (days)",
                     title=f"(a) ACC, coupled {ltype}-step")
        ax[0, 0].grid(False)
        fig.colorbar(im, ax=ax[0, 0], label="ACC")
        if len(a):
            pa = a.pivot(index="variable", columns="lead", values="ACC")
            diff = (pc.loc[pa.index] - pa)
            v = max(0.02, np.nanmax(np.abs(diff.values)))
            im = ax[0, 1].imshow(diff.values, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
            ax[0, 1].set(yticks=range(len(diff)), yticklabels=diff.index,
                         xticks=range(diff.shape[1]), xticklabels=diff.columns,
                         xlabel="Lead time (days)", title="(b) ACC difference, coupled − ATM")
            ax[0, 1].grid(False)
            fig.colorbar(im, ax=ax[0, 1], label="ΔACC")
        fig.savefig(os.path.join(out, f"fig_variables_{ltype}.png"))
        plt.close(fig)


def _map(ax, field, store, region, cmap, vmin, vmax, title):
    ext = [store.lon.min(), store.lon.max(), store.lat.min(), store.lat.max()]
    im = ax.imshow(field, extent=ext, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.contour(store.lon, store.lat, store.land.astype(float), levels=[0.5], colors=INK2, linewidths=0.6)
    ax.contour(store.lon, store.lat, region.astype(float), levels=[0.5], colors=INK, linewidths=1.0)
    ax.set(title=title, xlabel="Longitude (°E)", ylabel="Latitude (°)")
    ax.grid(False)
    return im


def coupling_maps(out, coupling, store, region):
    """Fig. 1 analogue at 7-day lead."""
    names = ["ERA5"] + [n for n in ("coupled_multi", "coupled_single") if n in coupling]
    fig, ax = plt.subplots(2, len(names), figsize=(4.4 * len(names), 8), squeeze=False,
                           gridspec_kw=dict(hspace=0.35))
    for j, n in enumerate(names):
        t = "ERA5 (observed)" if n == "ERA5" else LABEL[n] + ", day 7"
        land = store.land.astype(bool)   # soil moisture is undefined over the ocean
        im = _map(ax[0, j], np.where(land, coupling[n]["sm_tmax"], np.nan), store, region,
                  "RdBu_r", -0.9, 0.9, "SM–Tmax: " + t)
        _map(ax[1, j], np.where(land, coupling[n]["sm_lh"], np.nan), store, region,
             "RdBu_r", -0.9, 0.9, "SM–LH: " + t)
    fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.08,
                 label="Correlation of daily anomalies (r)")
    fig.savefig(os.path.join(out, "fig_coupling_strength.png"))
    plt.close(fig)


def threshold_map(out, thr, store, region):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = _map(ax, np.where(store.land, thr, np.nan), store, region, "YlOrRd",
              np.nanpercentile(thr[store.land], 2), np.nanpercentile(thr[store.land], 98),
              "SAWS heatwave threshold (°C)\nhottest-month mean Tmax + 5 °C")
    fig.colorbar(im, ax=ax, label="°C")
    fig.savefig(os.path.join(out, "fig_saws_threshold.png"))
    plt.close(fig)


def case_study(out, case, region, obs, models, clim):
    """Fig. 5 analogue: area-mean 7-day forecasts over South Africa."""
    panels = [("z500", "(a) Z500", "m² s⁻²", 1), ("sm1", "(b) Soil moisture, layer 1", "m³ m⁻³", 1),
              ("sh", "(c) Sensible heat flux", "W m⁻²", 1), ("lh", "(d) Latent heat flux", "W m⁻²", 1),
              ("tmax", "(e) Tmax", "°C", -273.15), ("tmin", "(f) Tmin", "°C", -273.15)]
    x = np.arange(1, len(case["dates"]) + 1)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.2))
    for a, (v, title, unit, conv) in zip(ax.ravel(), panels):
        off = conv if conv < 0 else 0
        a.plot(x, clim[v][:, region].mean(-1) + off, color=MUTED, linestyle=":", linewidth=1.5,
               label="Climatology")
        a.plot(x, obs["ERA5"][v][:, region].mean(-1) + off, color=INK, linewidth=2, marker="o",
               markersize=4, label="ERA5")
        for n in ("atm_multi", "coupled_multi"):
            if n in models and v in models[n]:
                a.plot(x, models[n][v][:, region].mean(-1) + off, **_style(n))
        a.set(title=title, ylabel=unit, xticks=x)
        a.set_xticklabels([d[5:] for d in case["dates"]], rotation=45, fontsize=7)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"Case study: forecasts started {case['start']} (largest heatwave in test set), "
                 "South Africa area mean", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_case_study.png"))
    plt.close(fig)
