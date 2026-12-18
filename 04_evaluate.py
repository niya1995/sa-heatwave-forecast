"""Step 4 — evaluate all trained models on the test seasons; writes outputs/."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402

from hw.evaluate import run  # noqa: E402
from hw.utils import load_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    run(load_config(ap.parse_args().config))
