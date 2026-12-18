"""Step 2 — climatology, anomalies and normalization -> data/processed/."""
import argparse

from hw.preprocess import build
from hw.utils import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    build(load_config(ap.parse_args().config))
