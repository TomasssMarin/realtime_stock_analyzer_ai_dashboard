
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yfinance as yf
import pandas as pd
from prophet import Prophet
import uvicorn

app = FastAPI()

origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TickerRequest(BaseModel):
    symbol: str

@app.post("/history")
def get_history(request: TickerRequest):
    df = yf.download(request.symbol, period="1y")
    df.reset_index(inplace=True)
    return df.to_dict(orient="records")

@app.post("/forecast")
def forecast(request: TickerRequest):
    df = yf.download(request.symbol, period="2y")
    df.reset_index(inplace=True)
    df = df[["Date", "Close"]]
    df.columns = ["ds", "y"]
    model = Prophet()
    model.fit(df)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(30).to_dict(orient="records")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
