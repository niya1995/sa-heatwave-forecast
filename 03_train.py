"""Step 3 — train one of the four models.

    python 03_train.py --model coupled --loss multi     # the proposed model
    python 03_train.py --model coupled --loss single
    python 03_train.py --model atm --loss multi
    python 03_train.py --model atm --loss single
    python 03_train.py --all                            # all four, one after another

Add --resume to continue after an interruption.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # unsupported MPS ops fall back to CPU

import argparse  # noqa: E402

from hw.train import train  # noqa: E402
from hw.utils import load_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", choices=["coupled", "atm"])
    ap.add_argument("--loss", choices=["multi", "single"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-batches", type=int, default=None, help="debug: limit batches per epoch")
    a = ap.parse_args()
    cfg = load_config(a.config)
    runs = ([("coupled", "multi"), ("atm", "multi"), ("coupled", "single"), ("atm", "single")]
            if a.all else [(a.model, a.loss)])
    if None in runs[0]:
        ap.error("give --model and --loss, or --all")
    for m, l in runs:
        train(cfg, m, l, resume=a.resume, max_batches=a.max_batches)
