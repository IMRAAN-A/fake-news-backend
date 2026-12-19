
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

from text_utils import clean_text

# Create FastAPI application
app = FastAPI(
    title="Fake News Detection API",
    description="API for detecting fake and real news",
    version="1.0"
)

# Allow React frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://feeds-wine-five.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained machine learning model
model = joblib.load("model/fake_news_model.pkl")

# Define input format
class NewsRequest(BaseModel):
    text: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Fake News Detection API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict_news(news: NewsRequest):

    # Check empty input
    if not news.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter news text"
        )

    # Clean incoming news
    cleaned_text = clean_text(news.text)

    # Make prediction
    prediction = int(model.predict([cleaned_text])[0])

    # Convert prediction into result
    if prediction == 0:
        result = "FAKE NEWS"
    else:
        result = "REAL NEWS"

    # Return response
    return {
        "prediction": result,
        "message": "Prediction completed successfully"
    }
