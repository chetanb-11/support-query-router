import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Support Query Router")
model = joblib.load("model.joblib")

class Query(BaseModel):
    text: str = Field(min_length=3, max_length=500)

@app.post("/predict")
def predict(query: Query):
    scores = model.predict_proba([query.text])[0]
    best = scores.argmax()
    return{
        "category": str(model.classes_[best]),
        "confidence": round(float(scores[best]), 3),
    }