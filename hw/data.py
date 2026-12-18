"""PyTorch dataset of (initial day, next K days) windows inside one season."""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import in_range, season_of


class Store:
    """Lazy handle to the processed arrays (safe to pickle into DataLoader workers)."""

    def __init__(self, processed_dir):
        self.dir = processed_dir
        self.dates = pd.to_datetime(np.load(os.path.join(processed_dir, "dates.npy")))
        st = np.load(os.path.join(processed_dir, "stats.npz"))
        self.mean, self.std = st["mean"], st["std"]
        self.land, self.lat, self.lon = st["land"], st["lat"], st["lon"]
        self.clim = None
        self._arr = None

    @property
    def arr(self):
        if self._arr is None:
            self._arr = np.load(os.path.join(self.dir, "norm.npy"), mmap_mode="r")
        return self._arr

    def load_clim(self):
        if self.clim is None:
            self.clim = np.load(os.path.join(self.dir, "clim.npy"))
        return self.clim

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_arr"] = None
        d["clim"] = None
        return d

    def valid_starts(self, seasons, k):
        """Indices i such that days i..i+k are consecutive and in the season range."""
        d = self.dates.values
        out = []
        for i in range(len(d) - k):
            if not in_range(season_of(d[i]), seasons):
                continue
            if (d[i + k] - d[i]) == np.timedelta64(k, "D") and season_of(d[i + k]) == season_of(d[i]):
                out.append(i)
        return np.array(out)


class WindowDataset(Dataset):
    def __init__(self, store, seasons, k, in_idx, out_idx):
        self.s = store
        self.k = k
        self.starts = store.valid_starts(seasons, k)
        self.in_idx = np.array(in_idx)
        self.out_idx = np.array(out_idx)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, j):
        i = self.starts[j]
        block = np.asarray(self.s.arr[i:i + self.k + 1])          # (k+1, C, H, W)
        x0 = torch.from_numpy(block[0, self.in_idx].copy())
        y = torch.from_numpy(block[1:, self.out_idx].copy())     # (k, Cout, H, W)
        return x0, y
