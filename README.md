MSME Forecasting — quick start

This repository trains an AutoGluon TimeSeries model on `data/MSME_Demand_12Months.csv` and saves a predictor to `models/chronos_model`.

Prerequisites
- Python 3.10 (recommended)
- Git (optional)

Quick setup (Windows PowerShell)
1) Create and activate a Python 3.10 venv (recommended name `.venv310`):

```powershell
py -3.10 -m venv .venv310
.\.venv310\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Train (quick smoke / full)
- Quick smoke (preprocessing only):

```powershell
python -u src\train_chronos.py --smoke
```

- Full training (example for monthly data, 3-step horizon):

```powershell
python -u src\train_chronos.py --freq MS --prediction-length 3 --time-limit 600
```

Predict
- Predict for a single city (Chennai):

```powershell
python -u src\predict_chronos.py --city Chennai --horizon 3
```

- Predict for all series:

```powershell
python -u src\predict_chronos.py
```

Debug helpers
- A debug prediction runner that prints more details and writes debug CSVs:

```powershell
python -u src\debug_predict.py --city Chennai --horizon 3
```

Troubleshooting
- If you see "ImportError: Unable to import required dependencies: numpy" or errors about C extensions:
  - Make sure you use Python 3.10 and a fresh venv, then reinstall dependencies with:

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip uninstall -y numpy
python -m pip install -r requirements.txt
```

- If AutoGluon complains about irregular frequency or short series:
  - Use `--freq` (e.g. `MS` for month-start) and choose a smaller `--prediction-length` matching the series history.

Files of interest
- `src/train_chronos.py` — training script (supports `--smoke`, `--freq`, `--prediction-length`, `--time-limit`)
- `src/predict_chronos.py` — production prediction script (writes `models/chronos_model/predictions_*.csv`)
- `src/debug_predict.py` — verbose debug runner for predictions
- `data/MSME_Demand_12Months.csv` — input data
- `models/chronos_model/` — saved predictor and output CSVs

If you want, I can add plotting scripts, per-city output folders, or an interactive Jupyter notebook to visualize forecasts.

Running a simple prediction API (FastAPI)
---------------------------------------
To expose the predictor as a REST API you can run a small FastAPI server included at `src/app.py`.

Install the server dependencies in your active venv:

```powershell
python -m pip install fastapi uvicorn
```

Run the server:

```powershell
uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
```

Test the API (PowerShell example):

```powershell
Invoke-RestMethod -Method POST -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body (@{city='Chennai'; business_type='retail'; horizon=3} | ConvertTo-Json)
```

The server will return JSON forecasts (array of rows with item_id, timestamp, mean and quantiles).