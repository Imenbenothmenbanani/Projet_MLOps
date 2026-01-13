from fastapi import FastAPI
import mlflow.sklearn
import pandas as pd
from pydantic import BaseModel

app = FastAPI()
model = mlflow.sklearn.load_model('model_export')  # Ou path au modèle

class InputData(BaseModel):
    features: list[float]  # 30 features

@app.post("/predict")
def predict(data: InputData):
    df = pd.DataFrame([data.features])
    pred = model.predict(df)[0]
    return {"prediction": "M" if pred == 0 else "B"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)