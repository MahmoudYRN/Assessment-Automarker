from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Essay Auto Marker API")

# Load the trained model once when the API starts
model = joblib.load("essay_model.pkl")


class EssayRequest(BaseModel):
    essay: str

class EssayResponse(BaseModel):
    score: float

# home
@app.get("/")
def home():
    return {"message": "AutoMarker API is running"}

# endpoint to input answers for marking
@app.post("/predict", response_model=EssayResponse)
def predict(request: EssayRequest):
    score = model.predict([request.essay])[0]

    return EssayResponse(score=round(float(score), 1))