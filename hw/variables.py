"""Variable definitions (Table 1 of the paper) and channel grouping (Fig. 7)."""

PRESSURE_LEVELS = [1000, 850, 700, 500, 200]   # paper's Table 1 says "825": a typo, ERA5 has 850

# Every daily channel stored on disk, in a fixed order.
# preprocessing: "anom"  -> daily anomaly (calendar-day climatology removed)
#                "total" -> total field

"""sm1 0–7 cm deep
sm2   ← soil moisture,   7–28 cm deep
sm3   ← soil moisture,  28–100 cm deep"""
CHANNELS = []
for v in ["z", "t"]:
    for lev in PRESSURE_LEVELS:
        CHANNELS.append(dict(name=f"{v}{lev}", prep="anom"))
for v in ["q", "u", "v"]:
    for lev in PRESSURE_LEVELS:
        CHANNELS.append(dict(name=f"{v}{lev}", prep="total"))
CHANNELS += [
    dict(name="t2m", prep="anom"),     # K  (daily mean)
    dict(name="msl", prep="anom"),     # Pa air pressure at sea level
    dict(name="nlwr", prep="anom"),    # W m-2 surface net long-wave
    dict(name="nswr", prep="anom"),    # W m-2 surface net short-wave
    dict(name="tmax", prep="anom"),    # K  daily max of hourly 2 m temperature
    dict(name="tmin", prep="anom"),    # K  daily min of hourly 2 m temperature
    dict(name="lh", prep="anom"),      # W m-2 latent heat flux, positive UPWARD
    dict(name="sh", prep="anom"),      # W m-2 sensible heat flux, positive UPWARD
    dict(name="u10", prep="total"),
    dict(name="v10", prep="total"),
    dict(name="tp", prep="total"),     # stored as log1p(mm/day); diagnostic only
    dict(name="st1", prep="anom"), dict(name="st2", prep="anom"), dict(name="st3", prep="anom"),
    dict(name="sm1", prep="total"), dict(name="sm2", prep="total"), dict(name="sm3", prep="total"),
]
NAMES = [c["name"] for c in CHANNELS]
IDX = {n: i for i, n in enumerate(NAMES)}
N_CHANNELS = len(CHANNELS)          # 42
ANOM = [c["prep"] == "anom" for c in CHANNELS]
SOIL = {"st1", "st2", "st3", "sm1", "sm2", "sm3"}   # only meaningful over land
DIAGNOSTIC = {"tp"}                                  # predicted, never used as input


def _plev(vars_):
    return [f"{v}{lev}" for v in vars_ for lev in PRESSURE_LEVELS]


# Channel groups -> one encoder/decoder each (Fig. 7a).
GROUPS_COUPLED = {
    "atm_total": _plev(["q", "u", "v"]) + ["u10", "v10", "tp"],
    "land_total": ["sm1", "sm2", "sm3"],
    "atm_anom": _plev(["t", "z"]) + ["t2m", "msl", "nlwr", "nswr"],
    "land_anom": ["tmax", "tmin", "lh", "sh", "st1", "st2", "st3"],
}
# Atmosphere-only: no soil variables at all. Tmax/Tmin/LH/SH stay (the paper
# compares them in Fig. 4), moved into the atmospheric anomaly group.
GROUPS_ATM = {
    "atm_total": _plev(["q", "u", "v"]) + ["u10", "v10", "tp"],
    "atm_anom": _plev(["t", "z"]) + ["t2m", "msl", "nlwr", "nswr", "tmax", "tmin", "lh", "sh"],
}
LAND_GROUPS = {"land_total", "land_anom"}   # these use partial convolutions


def groups_for(model_type):
    return GROUPS_COUPLED if model_type == "coupled" else GROUPS_ATM


def all_channels(groups):
    return [n for g in groups.values() for n in g]
