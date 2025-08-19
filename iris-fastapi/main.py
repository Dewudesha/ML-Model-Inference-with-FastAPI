from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np


model = joblib.load("model.pkl")
features = joblib.load("features.pkl")
target_names = joblib.load("target_names.pkl")

app = FastAPI(title="Iris Flower Classifier API", description="Predict iris species using ML")


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Classifier API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: IrisInput):
    try:
       
        X_new = np.array([[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]])
        
        
        pred_class = model.predict(X_new)[0]
        pred_prob = np.max(model.predict_proba(X_new))

        return PredictionOutput(prediction=target_names[pred_class], confidence=float(pred_prob))
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "classification",
        "features": features.tolist(),
        "classes": target_names.tolist()
    }
