from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import pandas as pd
from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame

MODEL_DIR = os.path.join('models', 'chronos_model')
DATA_CSV = os.path.join('data', 'MSME_Demand_12Months.csv')

app = FastAPI(title='MSME Forecast API')

class PredictRequest(BaseModel):
    city: str
    business_type: str
    horizon: int = 3

# Load predictor on startup
predictor = None
@app.on_event('startup')
def load_predictor():
    global predictor
    predictor = TimeSeriesPredictor.load(MODEL_DIR)

@app.post('/predict')
def predict(req: PredictRequest):
    if predictor is None:
        raise HTTPException(status_code=500, detail='Predictor not loaded')
    # Prepare minimal dataframe for requested city/business
    try:
        df = pd.read_csv(DATA_CSV, parse_dates=['date'])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Failed to read data CSV: {e}')
    df['item_id'] = df['city'].astype(str) + '__' + df['business_type'].astype(str)
    df = df.rename(columns={'date': 'timestamp', 'demand_index': 'target'})
    df = df[[c for c in ['timestamp','item_id','target','infra_index','competition_index','suppliers_index','region','sales_volume'] if c in df.columns]]
    filter_str = f"{req.city}__{req.business_type}"
    df = df[df['item_id'] == filter_str]
    if df.empty:
        raise HTTPException(status_code=404, detail='No series found for city/business_type')
    ts_df = TimeSeriesDataFrame.from_data_frame(df)
    # override horizon quickly
    try:
        predictor._trainer.prediction_length = req.horizon
    except Exception:
        pass
    forecasts = predictor.predict(ts_df)
    # Convert forecasts to pandas (using to_data_frame fallback)
    if hasattr(forecasts, 'to_pandas'):
        fdf = forecasts.to_pandas().reset_index()
    elif hasattr(forecasts, 'to_data_frame'):
        fdf = forecasts.to_data_frame().reset_index()
    else:
        fdf = pd.DataFrame(forecasts)
    # return JSON
    return fdf.to_dict(orient='records')
