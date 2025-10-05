"""
Train TimeSeries model (AutoGluon) on the MSME demand CSV.
Saves model to models/chronos_model/
"""

import os
import argparse
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

# ---------- CONFIG ----------
DATA_CSV = os.path.join("data", "MSME_Demand_12Months.csv")
MODEL_DIR = os.path.join("models", "chronos_model")
PREDICTION_LENGTH = 30   # forecast horizon (days). Adjust as needed.
TIME_LIMIT = 1800        # seconds (max run). Increase if you have more time/GPU.
# ----------------------------

def main(smoke: bool = False, freq: str = None, prediction_length: int = PREDICTION_LENGTH, time_limit: int = TIME_LIMIT):
    # Early debug print so we can see the script started immediately and PID for process checks
    print("Script started. PID:", os.getpid(), "smoke_mode=", smoke)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading CSV:", DATA_CSV)
    df = pd.read_csv(DATA_CSV, parse_dates=["date"])

    # Rename columns to the names AutoGluon TimeSeries expects:
    # timestamp, item_id (series id), target
    # We'll treat each city+business_type pair as a separate series to capture different businesses in same city.
    df["item_id"] = df["city"].astype(str) + "__" + df["business_type"].astype(str)
    df = df.rename(columns={"date": "timestamp", "demand_index": "target"})

    # Keep only necessary columns (but static cols are allowed and useful)
    # AutoGluon will accept additional columns as static features if present
    keep_cols = ["timestamp", "item_id", "target", "infra_index", "competition_index", "suppliers_index", "region", "sales_volume"]
    df = df[[c for c in keep_cols if c in df.columns]]

    print("Sample rows:")
    print(df.head())

    # Convert to TimeSeriesDataFrame
    ts_df = TimeSeriesDataFrame.from_data_frame(df)

    # Train/test split (AutoGluon convenience) — uses last prediction_length steps for test.
    print(f"Using prediction_length={prediction_length}")
    train_data, test_data = ts_df.train_test_split(prediction_length=prediction_length)
    print("Train series:", len(train_data))
    print("Test series:", len(test_data))

    # If smoke mode is requested, stop here to verify script startup and preprocessing work
    if smoke:
        print("Smoke mode: finished preprocessing. Exiting before heavy training.")
        return

    # If a frequency was provided, attempt to convert both train and test dataframes
    if freq:
        print(f"Attempting to convert series frequency to: {freq}")
        try:
            train_data = train_data.convert_frequency(freq=freq)
            test_data = test_data.convert_frequency(freq=freq)
            print("Successfully converted frequency for train/test data.")
        except Exception as e:
            print("Failed to convert frequency:", e)
            print("You may need to choose a different freq string (e.g., 'D', 'MS', 'W') or inspect timestamps for irregular gaps.")
            raise

    # Initialize predictor — use the CLI-provided prediction_length and optionally freq
    predictor_kwargs = {
        'prediction_length': prediction_length,
        'path': MODEL_DIR,
        'eval_metric': 'MAE',
    }
    if freq:
        predictor_kwargs['freq'] = freq

    predictor = TimeSeriesPredictor(**predictor_kwargs)

    # Fit — presets determine time/quality tradeoff. Use time_limit to bound runtime.
    print("Starting training... this may take a while. (time_limit=", time_limit, ")")

    try:
        # Provide explicit fit params to relax history requirements for short series
        predictor.fit(
            train_data,
            presets="medium_quality",
            time_limit=time_limit,
            verbosity=2,
            num_val_windows=1,
            val_step_size=prediction_length,
        )
    except ValueError as e:
        # Provide actionable guidance for two common cases: frequency inference and short series
        msg = str(e)
        if "Frequency of train_data is not provided and cannot be inferred" in msg or "Cannot infer frequency" in msg:
            print("\nERROR: AutoGluon could not infer a regular frequency for your time series.")
            print("Two options to fix: (1) provide the freq when creating the predictor (TimeSeriesPredictor(freq='D'))")
            print("   or (2) convert your TimeSeriesDataFrame to a regular frequency using `train_data.convert_frequency(freq='D')` before fitting.")
            print("Common freq strings: 'D' (daily), 'H' (hourly), 'W' (weekly), 'M' or 'MS' (monthly start), 'Q' (quarterly).\n")
        elif "At least some time series in train_data must have" in msg or "must have >=" in msg or "Removing .* short time series" in msg:
            print("\nERROR: Your time series are too short for the current `prediction_length` and AutoGluon's defaults.")
            print(f"You provided prediction_length={prediction_length}. The dataset contains short series (median length was low).")
            print("Fixes: (a) reduce prediction_length (e.g. use 3 for monthly data), (b) increase available history per series, or (c) reduce num_val_windows/val_step_size in fit call.")
            print("To try quickly, re-run this script with a smaller prediction length, e.g:")
            print("  python src/train_chronos.py --freq MS --prediction-length 3")
        # re-raise so stack trace remains visible
        raise

    # Evaluate quickly on test set
    print("Evaluating on test set...")
    predictions = predictor.predict(test_data)
    try:
        # TimeSeriesPredictor.evaluate expects the test data and optional model name; it will call predict internally.
        eval_metrics = predictor.evaluate(test_data)
    except Exception as e:
        print("Evaluation failed:", e)
        print("If this persists, try running predictor.predict and then use a custom metric computation.")
        raise
    print("Evaluation metrics:", eval_metrics)

    # Save (predictor.save is also called automatically)
    predictor.save()
    print("Model saved to:", MODEL_DIR)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run quick preprocessing smoke-test and exit before training")
    parser.add_argument("--freq", type=str, default=None, help="Optional frequency to enforce on train/test data (e.g. 'D', 'MS')")
    parser.add_argument("--prediction-length", type=int, default=PREDICTION_LENGTH, help="Override prediction length used for train/test split and predictor")
    parser.add_argument("--time-limit", type=int, default=TIME_LIMIT, help="Override time_limit (seconds) for AutoGluon fit")
    args = parser.parse_args()
    main(smoke=args.smoke, freq=args.freq, prediction_length=args.prediction_length, time_limit=args.time_limit)
