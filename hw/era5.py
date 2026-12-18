"""Download ERA5 from the Copernicus Climate Data Store and convert it to daily values.

Daily values follow the paper (Methods, "Data"):
  * daily mean of every variable, except
  * Tmax / Tmin = daily max / min of hourly 2 m temperature.
Accumulated ERA5 fields (fluxes, precipitation) are turned into daily mean
rates. Raw files are deleted as soon as a month is processed, so the
download never needs more than a few GB of disk.
"""
import calendar
import os
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

from .variables import IDX, N_CHANNELS, PRESSURE_LEVELS

HOURS = [f"{h:02d}:00" for h in range(24)]

SINGLE_INSTANT = {   # CDS request name -> short name inside the netCDF
    "2m_temperature": "t2m",
    "mean_sea_level_pressure": "msl",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "soil_temperature_level_1": "stl1",
    "soil_temperature_level_2": "stl2",
    "soil_temperature_level_3": "stl3",
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "volumetric_soil_water_layer_3": "swvl3",
}
SINGLE_ACCUM = {
    "surface_latent_heat_flux": "slhf",
    "surface_sensible_heat_flux": "sshf",
    "surface_net_solar_radiation": "ssr",
    "surface_net_thermal_radiation": "str",
    "total_precipitation": "tp",
}
PRESSURE = {
    "geopotential": "z",
    "temperature": "t",
    "specific_humidity": "q",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
}


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------
def _base(area, grid, year, months):
    return {
        "product_type": ["reanalysis"],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in months],
        "day": [f"{d:02d}" for d in range(1, 32)],   # invalid days are ignored by CDS
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(area),
        "grid": [grid, grid],
    }


def build_requests(area, grid, year, months, pressure_times):
    r_inst = _base(area, grid, year, months) | {"variable": list(SINGLE_INSTANT), "time": HOURS}
    r_acc = _base(area, grid, year, months) | {"variable": list(SINGLE_ACCUM), "time": HOURS}
    r_pl = _base(area, grid, year, months) | {
        "variable": list(PRESSURE),
        "pressure_level": [str(p) for p in PRESSURE_LEVELS],
        "time": list(pressure_times),
    }
    return [
        ("reanalysis-era5-single-levels", r_inst, "instant"),
        ("reanalysis-era5-single-levels", r_acc, "accum"),
        ("reanalysis-era5-pressure-levels", r_pl, "pressure"),
    ]


def retrieve(dataset, request, target, retries=3):
    import cdsapi
    for attempt in range(1, retries + 1):
        try:
            cdsapi.Client(quiet=True, progress=False).retrieve(dataset, request, target)
            return
        except Exception as e:   # noqa: BLE001
            msg = str(e).lower()
            if any(k in msg for k in ("too large", "cost limit", "exceeded", "limits")):
                raise RequestTooLarge(str(e)) from e
            if "licence" in msg or "license" in msg or "terms" in msg:
                raise RuntimeError(
                    "CDS refused the request because the dataset licence is not accepted.\n"
                    "Open the dataset page on cds.climate.copernicus.eu, scroll to "
                    "'Terms of use' and click Accept (needed once for single-levels AND "
                    "pressure-levels)."
                ) from e
            if attempt == retries:
                raise
            wait = 60 * attempt
            print(f"  request failed ({e}); retrying in {wait}s")
            time.sleep(wait)


class RequestTooLarge(Exception):
    pass


# --------------------------------------------------------------------------
# Reading CDS netCDF files (new CDS format)
# --------------------------------------------------------------------------
def open_cds_file(path):
    """Open a CDS download. The new CDS sometimes returns a zip of several netCDFs."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic[:2] == b"PK":
        out = path + "_unzipped"
        os.makedirs(out, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
        files = sorted(os.path.join(out, n) for n in os.listdir(out) if n.endswith(".nc"))
        ds = xr.merge([_clean(xr.open_dataset(f)) for f in files], compat="override")
    else:
        ds = _clean(xr.open_dataset(path))
    return ds.load()


def _clean(ds):
    ren = {}
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ren["valid_time"] = "time"
    if "pressure_level" in ds.coords:
        ren["pressure_level"] = "level"
    ds = ds.rename(ren)
    for c in ("number", "expver"):
        if c in ds.coords:
            ds = ds.drop_vars(c)
    if ds.latitude[0] < ds.latitude[-1]:          # make latitude north -> south
        ds = ds.isel(latitude=slice(None, None, -1))
    return ds


# --------------------------------------------------------------------------
# Hourly -> daily
# --------------------------------------------------------------------------
def _daily_mean(da):
    return da.resample(time="1D").mean()


def _daily_accum_rate(da, min_hours=12):
    """Accumulated field stamped at the END of each hour -> mean hourly amount per day.

    Shifting by one hour assigns each accumulation to the hour it covers. Days
    with fewer than `min_hours` hours (request edges) are dropped.
    """
    da = da.assign_coords(time=da.time - pd.Timedelta(hours=1))
    cnt = da.resample(time="1D").count()
    mean = da.resample(time="1D").mean()
    return mean.where(cnt.max(("latitude", "longitude")) >= min_hours, drop=True)


def to_daily(ds_inst, ds_acc, ds_pl):
    """Return dict {date: array (N_CHANNELS, H, W) float32}."""
    out = {}
    t2 = ds_inst["t2m"]
    fields = {
        "t2m": _daily_mean(t2),
        "tmax": t2.resample(time="1D").max(),
        "tmin": t2.resample(time="1D").min(),
        "msl": _daily_mean(ds_inst["msl"]),
        "u10": _daily_mean(ds_inst["u10"]),
        "v10": _daily_mean(ds_inst["v10"]),
    }
    for k in (1, 2, 3):
        fields[f"st{k}"] = _daily_mean(ds_inst[f"stl{k}"])
        fields[f"sm{k}"] = _daily_mean(ds_inst[f"swvl{k}"])
    # J m-2 per hour -> W m-2 ; ERA5 turbulent fluxes are positive DOWNWARD,
    # we flip them so LH/SH are positive upward (the usual convention).
    fields["lh"] = -_daily_accum_rate(ds_acc["slhf"]) / 3600.0
    fields["sh"] = -_daily_accum_rate(ds_acc["sshf"]) / 3600.0
    fields["nswr"] = _daily_accum_rate(ds_acc["ssr"]) / 3600.0
    fields["nlwr"] = _daily_accum_rate(ds_acc["str"]) / 3600.0
    # m per hour -> mm per day, stored as log1p for a less skewed distribution
    fields["tp"] = np.log1p(np.clip(_daily_accum_rate(ds_acc["tp"]) * 24 * 1000.0, 0, None))
    for short, var in (("z", "z"), ("t", "t"), ("q", "q"), ("u", "u"), ("v", "v")):
        dm = _daily_mean(ds_pl[var])
        for lev in PRESSURE_LEVELS:
            fields[f"{short}{lev}"] = dm.sel(level=lev)

    # Only keep days present in every field
    common = None
    for da in fields.values():
        d = set(pd.DatetimeIndex(da.time.values).normalize())
        common = d if common is None else common & d
    for day in sorted(common):
        arr = np.empty((N_CHANNELS,) + t2.shape[1:], np.float32)
        for name, da in fields.items():
            arr[IDX[name]] = da.sel(time=day).values
        out[pd.Timestamp(day)] = np.nan_to_num(arr, nan=0.0)
    return out


def save_months(daily, daily_dir, year, months):
    for m in months:
        days = sorted(d for d in daily if d.year == year and d.month == m)
        n_expected = calendar.monthrange(year, m)[1]
        if len(days) < n_expected - 1:
            print(f"  WARNING {year}-{m:02d}: only {len(days)}/{n_expected} days")
        if not days:
            continue
        np.savez(
            os.path.join(daily_dir, f"{year}_{m:02d}.npz"),
            data=np.stack([daily[d] for d in days]),
            dates=np.array([d.strftime("%Y-%m-%d") for d in days]),
        )


def process_chunk(year, months, cfg):
    raw_dir, daily_dir = cfg["paths"]["raw_dir"], cfg["paths"]["daily_dir"]
    area, grid = cfg["domain"]["area"], cfg["domain"]["grid"]
    tag = f"{year}_{'-'.join(f'{m:02d}' for m in months)}"
    files = {}
    for dataset, req, kind in build_requests(area, grid, year, months,
                                             cfg["download"]["pressure_times"]):
        target = os.path.join(raw_dir, f"{tag}_{kind}.nc")
        if not os.path.exists(target):
            retrieve(dataset, req, target + ".part")
            os.replace(target + ".part", target)
        files[kind] = target
    ds = {k: open_cds_file(v) for k, v in files.items()}
    daily = to_daily(ds["instant"], ds["accum"], ds["pressure"])
    # The accumulated request misses 00 UTC of the day after the last day; take
    # the last day from the previous hours (handled by min_hours) — nothing to do.
    save_months(daily, daily_dir, year, months)
    for v in files.values():
        os.remove(v)
        shutil.rmtree(v + "_unzipped", ignore_errors=True)
    return tag


def download_static(cfg):
    """Land-sea mask and grid coordinates (one small request)."""
    path = os.path.join(cfg["paths"]["daily_dir"], "static.npz")
    if os.path.exists(path):
        return path
    area, grid = cfg["domain"]["area"], cfg["domain"]["grid"]
    req = {
        "product_type": ["reanalysis"], "variable": ["land_sea_mask"],
        "year": ["2000"], "month": ["01"], "day": ["01"], "time": ["00:00"],
        "data_format": "netcdf", "download_format": "unarchived",
        "area": list(area), "grid": [grid, grid],
    }
    target = os.path.join(cfg["paths"]["raw_dir"], "static.nc")
    retrieve("reanalysis-era5-single-levels", req, target)
    ds = open_cds_file(target)
    lsm = ds["lsm"].isel(time=0).values if "time" in ds["lsm"].dims else ds["lsm"].values
    np.savez(path, lsm=lsm.astype(np.float32),
             lat=ds.latitude.values.astype(np.float32),
             lon=ds.longitude.values.astype(np.float32))
    os.remove(target)
    return path
