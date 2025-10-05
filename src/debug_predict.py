"""
Debug helper to run predictions step-by-step with clear logging.
Run: python -u src\debug_predict.py --city Chennai --horizon 3
"""
import argparse
import traceback
import os
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

MODEL_DIR = os.path.join("models", "chronos_model")
DATA_CSV = os.path.join("data", "MSME_Demand_12Months.csv")

def load_predictor(path=MODEL_DIR):
    print("Loading predictor from", path)
    predictor = TimeSeriesPredictor.load(path)
    print("Predictor loaded. model_names property available:", hasattr(predictor, 'model_names'))
    try:
        # print available model names if present
        if hasattr(predictor, 'model_names'):
            print('Available models:', predictor.model_names)
    except Exception:
        print('Could not read predictor.model_names')
    return predictor

def prepare_ts_df(data_csv, filter_city=None):
    print('Loading CSV for prediction from', data_csv)
    df = pd.read_csv(data_csv, parse_dates=['date'])
    df['item_id'] = df['city'].astype(str) + '__' + df['business_type'].astype(str)
    df = df.rename(columns={'date': 'timestamp', 'demand_index': 'target'})
    keep_cols = ['timestamp','item_id','target','infra_index','competition_index','suppliers_index','region','sales_volume']
    df = df[[c for c in keep_cols if c in df.columns]]
    if filter_city:
        df = df[df['item_id'].str.contains(filter_city)]
    print('Prepared DataFrame rows:', len(df), 'unique series:', df['item_id'].nunique())
    if len(df) == 0:
        print('No rows after filtering — aborting')
        return None
    ts_df = TimeSeriesDataFrame.from_data_frame(df)
    print('TimeSeriesDataFrame contains series:', len(ts_df))
    return ts_df

def main(city=None, horizon=None):
    try:
        predictor = load_predictor()
    except Exception:
        print('Failed to load predictor:')
        traceback.print_exc()
        return

    ts_df = prepare_ts_df(DATA_CSV, filter_city=city)
    if ts_df is None:
        return

    if horizon is not None:
        # internal override — best to retrain for different horizon, but we set trainer property for quick test
        try:
            predictor._trainer.prediction_length = horizon
            print('Overrode prediction length to', horizon)
        except Exception:
            print('Could not override trainer.prediction_length')

    print('Running predictions for', len(ts_df), 'series')
    try:
        forecasts = predictor.predict(ts_df)
        print('Predictions done. Attempting to convert to pandas...')
        # Preferred path
        if hasattr(forecasts, 'to_pandas'):
            fdf = forecasts.to_pandas().reset_index()
        else:
            # Diagnostic output to help us understand the returned object
            print('Forecasts type:', type(forecasts))
            print('Forecasts dir():', [n for n in dir(forecasts) if not n.startswith('_')])
            # Try alternative conversion methods
            if hasattr(forecasts, 'to_long_dataframe'):
                print('Using to_long_dataframe()')
                fdf = forecasts.to_long_dataframe().reset_index()
            elif hasattr(forecasts, 'to_dataframe'):
                print('Using to_dataframe()')
                fdf = forecasts.to_dataframe().reset_index()
            else:
                # Last resort: try to coerce to pandas DataFrame
                try:
                    import pandas as _pd
                    fdf = _pd.DataFrame(forecasts)
                    try:
                        fdf = fdf.reset_index()
                    except Exception:
                        pass
                except Exception as e:
                    print('Could not convert forecasts to pandas automatically:', e)
                    raise

        out_csv = os.path.join(MODEL_DIR, f'predictions_debug_{city or "all"}.csv')
        fdf.to_csv(out_csv, index=False)
        print('Saved debug predictions to:', out_csv)
        print(fdf.head())
    except Exception:
        print('Prediction failed with traceback:')
        traceback.print_exc()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default=None)
    parser.add_argument('--horizon', type=int, default=None)
    args = parser.parse_args()
    main(city=args.city, horizon=args.horizon)
