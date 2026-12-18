# South Africa land–atmosphere coupled heatwave forecasting

Deep-learning forecasts (1–7 days ahead) of summer heatwaves over South Africa, comparing a
**land–atmosphere coupled** U-Net with an **atmosphere-only** U-Net, each trained with a
single-step or a multi-step (7-day rollout) loss. Adapted from Cho et al. (2026),
*npj Climate and Atmospheric Science* 9:85.

- **Domain:** 10–41.5°S, 8–47.5°E at 0.5° (64 × 80 grid); evaluation on South African land
- **Period:** Oct–Mar seasons 1985/86 – 2022/23 (train 1985–2014, validate 2015–2016, test 2017–2022)
- **Heatwave definition (SAWS):** Tmax ≥ 5 °C above the mean Tmax of the hottest month for ≥ 3 consecutive days

All settings live in [`config.yaml`](config.yaml).

## Setup

```bash
pip install -r requirements.txt
```

ERA5 data comes from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu).
Create `~/.cdsapirc` with your own CDS token and accept the licences of **both**
`reanalysis-era5-single-levels` and `reanalysis-era5-pressure-levels` on the CDS website.
Never commit this file.

## Pipeline

```bash
python 01_download.py --test   # check your CDS setup with one month
python 01_download.py          # full download → data/daily/ (~6 GB, resumable)
python 02_preprocess.py        # climatology + normalization → data/processed/ (~6 GB)
python 03_train.py --all       # trains the four models → checkpoints/
python 04_evaluate.py          # test-season skill → outputs/
python 05_explore_heatwaves.py # optional: observed heatwave climatology → outputs/explore/
python 06_extra_figures.py     # optional: extra figures → outputs/extra/
python benchmark.py            # optional: speed benchmark
```

## Repository layout

| Path | Contents |
|---|---|
| `01_…06_*.py` | Pipeline steps (see above) |
| `hw/` | Package: ERA5 download, preprocessing, U-Net model, training, evaluation, plots |
| `outputs/` | Result tables (CSV/JSON) and figures from the runs in the thesis |
| `checkpoints/*_log.csv` | Training logs of the four models |
| `heatwave_onset_1-5_days_LSTM.ipynb` | Earlier LSTM experiment for heatwave onset at 1–5 days |

**Not included** (too large for GitHub): the ERA5/Open-Meteo data (`data/`, `dataset/`, ~11 GB),
which you can rebuild with steps 1–2, and the trained model weights (`checkpoints/*.pt`, ~310 MB).

## Data licence

ERA5 data: Hersbach et al. (2020), Copernicus Climate Change Service (C3S) Climate Data Store,
used under the Copernicus licence.
