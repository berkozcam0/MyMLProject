from fastapi import FastAPI, Request, Response
import pickle
import pandas as pd
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse


app = FastAPI()
templates=Jinja2Templates(directory="templates")

with open("FinalProject2.pkl", "rb") as f:
    saved_data = pickle.load(f)
    model = saved_data["model"]

class ModelFeatures(BaseModel):
    age: int
    sex: str
    bmi: float
    children: int
    smoker: str
    region: str

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})




@app.post("/predict")
async def predict(features: ModelFeatures):
    input_features = pd.DataFrame([features.model_dump()])
    print(input_features)

    prediction = model.predict(input_features)
    return {"predicted_price": prediction[0]}  # tek değer olduğu için [0]

