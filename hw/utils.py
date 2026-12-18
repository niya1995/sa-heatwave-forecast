import os
import random

import numpy as np
import pandas as pd
import yaml

SEASON_DAYS = 182   # Oct(31)+Nov(30)+Dec(31)+Jan(31)+Feb(28)+Mar(31); Feb 29 maps onto Feb 28


def load_config(path="config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for p in cfg["paths"].values():
        os.makedirs(p, exist_ok=True)
    return cfg


def season_of(date):
    """Season label = year in which the Oct–Mar season starts."""
    d = pd.Timestamp(date)
    return d.year if d.month >= 7 else d.year - 1


def season_day(date):
    """0..181 index of a date inside its Oct–Mar season (Feb 29 -> Feb 28)."""
    d = pd.Timestamp(date)
    if d.month == 2 and d.day == 29:
        d = d - pd.Timedelta(days=1)
    start = pd.Timestamp(season_of(d), 10, 1)
    idx = (d - start).days
    # remove the leap day from the count for dates after Feb 29
    if d.month == 3 and calendar_isleap(d.year):
        idx -= 1
    return idx


def calendar_isleap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def in_range(season, rng):
    return rng[0] <= season <= rng[1]


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
