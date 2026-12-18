"""Step 1 — download ERA5 for the South Africa domain and convert it to daily files.

    python 01_download.py            # everything (resumable: re-run after any interruption)
    python 01_download.py --test     # one month only, to check your CDS setup first

Before running: create ~/.cdsapirc with your Copernicus token and accept the
licence of BOTH datasets on the CDS website (see README).
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from hw.era5 import RequestTooLarge, download_static, process_chunk
from hw.utils import load_config


def chunks(cfg):
    p = cfg["period"]
    n = cfg["download"]["months_per_request"]
    out = []
    for s in range(p["first_season"], p["last_season"] + 1):
        for year, months in ((s, [10, 11, 12]), (s + 1, [1, 2, 3])):
            for i in range(0, 3, n):
                out.append((year, months[i:i + n]))
    return out


def done(cfg, year, months):
    return all(os.path.exists(os.path.join(cfg["paths"]["daily_dir"], f"{year}_{m:02d}.npz"))
               for m in months)


def work(year, months, cfg):
    try:
        return process_chunk(year, months, cfg)
    except RequestTooLarge:
        if len(months) == 1:
            raise
        print(f"  {year} {months}: request too large for CDS, splitting by month")
        return ", ".join(process_chunk(year, [m], cfg) for m in months)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--test", action="store_true", help="download a single month only")
    args = ap.parse_args()
    cfg = load_config(args.config)

    print("downloading land-sea mask ...")
    download_static(cfg)
    todo = [c for c in chunks(cfg) if not done(cfg, *c)]
    if args.test:
        todo = [(cfg["period"]["first_season"], [10])]
    print(f"{len(todo)} chunks to download (each = 3 CDS requests). Requests wait in the CDS "
          "queue, so expect many hours in total; you can stop and restart any time.")
    with ThreadPoolExecutor(cfg["download"]["parallel_requests"]) as ex:
        futs = {ex.submit(work, y, m, cfg): (y, m) for y, m in todo}
        for k, f in enumerate(as_completed(futs), 1):
            y, m = futs[f]
            try:
                print(f"[{k}/{len(todo)}] done {f.result()}")
            except Exception as e:  # noqa: BLE001
                print(f"[{k}/{len(todo)}] FAILED {y} {m}: {e}\n  (re-run the script to retry)")


if __name__ == "__main__":
    main()
