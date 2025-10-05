"""
Load the saved model and produce forecasts for a single city (or all).
Usage examples:
  python src/predict_chronos.py --city Chennai --horizon 30
  python src/predict_chronos.py        # predicts for all series in data file
Outputs: CSVs written to models/chronos_model/
"""

import argparse
import os
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

MODEL_DIR = os.path.join("models", "chronos_model")
DATA_CSV = os.path.join("data", "MSME_Demand_12Months.csv")

def load_predictor(path=MODEL_DIR):
    print("Loading predictor from", path)
    predictor = TimeSeriesPredictor.load(path)
    return predictor

def prepare_ts_df(data_csv, filter_city=None):
    df = pd.read_csv(data_csv, parse_dates=["date"])
    df["item_id"] = df["city"].astype(str) + "__" + df["business_type"].astype(str)
    df = df.rename(columns={"date": "timestamp", "demand_index": "target"})
    keep_cols = ["timestamp", "item_id", "target", "infra_index", "competition_index", "suppliers_index", "region", "sales_volume"]
    df = df[[c for c in keep_cols if c in df.columns]]
    if filter_city:
        df = df[df["item_id"].str.contains(filter_city)]
    ts_df = TimeSeriesDataFrame.from_data_frame(df)
    return ts_df

def main(city=None, horizon=None):
    predictor = load_predictor()
    ts_df = prepare_ts_df(DATA_CSV, filter_city=city)
    if horizon is not None:
        predictor._trainer.prediction_length = horizon  # optional override (internal), better to retrain for a different horizon
    print("Running predictions for", len(ts_df), "series")
    forecasts = predictor.predict(ts_df)
    # Convert to pandas and save per-series forecasts (robustly)
    print("Predictions done. Converting to pandas...")
    if hasattr(forecasts, 'to_pandas'):
        fdf = forecasts.to_pandas().reset_index()
    else:
        # try alternatives
        if hasattr(forecasts, 'to_long_dataframe'):
            fdf = forecasts.to_long_dataframe().reset_index()
        elif hasattr(forecasts, 'to_dataframe'):
            fdf = forecasts.to_dataframe().reset_index()
        elif hasattr(forecasts, 'to_data_frame'):
            fdf = forecasts.to_data_frame().reset_index()
        else:
            # fallback to coercing to pandas DataFrame
            import pandas as _pd
            fdf = _pd.DataFrame(forecasts)
            try:
                fdf = fdf.reset_index()
            except Exception:
                pass

    out_csv = os.path.join(MODEL_DIR, f"predictions_{city or 'all'}.csv")
    fdf.to_csv(out_csv, index=False)
    print("Saved predictions to:", out_csv)
    print(fdf.head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, default=None, help="City substring filter (e.g., Chennai)")
    parser.add_argument("--horizon", type=int, default=None, help="Optional override of prediction horizon")
    args = parser.parse_args()
    main(city=args.city, horizon=args.horizon)
