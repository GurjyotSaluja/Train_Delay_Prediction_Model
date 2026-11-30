import os
from datetime import date

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Train Delay Predictor")

model = joblib.load("train_delay.pkl")

class TrainInput(BaseModel):
    train_number: int          
    stop_seq: int              
    n_stops: int             
    journey_date: date         
    weather: str               

@app.get("/")
def home():
    
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"message": "Train Delay API chal rahi hai! Test karne ke liye /docs kholo."}

@app.post("/predict")
def predict(data: TrainInput):

    dow = data.journey_date.weekday()      
    is_weekend = int(dow >= 5)             
    month = data.journey_date.month        

    row = pd.DataFrame([{
        "train_number": data.train_number,
        "stop_seq": data.stop_seq,
        "n_stops": data.n_stops,
        "month": month,
        "dow": dow,
        "is_weekend": is_weekend,
        "weather": data.weather.strip().title(),   
    }])

    
    pred = float(model.predict(row)[0])
    pred = max(pred, 0)    

    return {
        "predicted_delay_min": round(pred, 1),
        "is_delayed": pred > 0,
    }