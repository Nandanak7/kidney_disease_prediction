from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import uvicorn

app = FastAPI(title="Kidney Disease Prediction API")

# Load model and encoder
MODEL_PATH = "best_model.joblib"
ENCODER_PATH = "label_encoder.joblib"

model = None
encoder = None

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        model = joblib.load(MODEL_PATH)
        encoder = joblib.load(ENCODER_PATH)
        print("Model and Encoder loaded successfully.")
    else:
        print("Warning: Model or Encoder file not found.")
except Exception as e:
    print(f"Error loading model/encoder: {e}")

class KidneyData(BaseModel):
    Age: float
    Gender: int
    BMI: float
    Systolic_BP: float
    Diastolic_BP: float
    Heart_Rate: float
    Serum_Creatinine: float
    Blood_Urea_Nitrogen: float
    eGFR: float
    Urine_Albumin: float
    Urine_Protein: float
    Albumin_Creatinine_Ratio: float
    Urine_Specific_Gravity: float
    Sodium: float
    Potassium: float
    Calcium: float
    Phosphorus: float
    Chloride: float
    Bicarbonate: float
    Hemoglobin: float
    RBC_Count: float
    WBC_Count: float
    Platelet_Count: float
    Packed_Cell_Volume: float
    Blood_Glucose_Random: float
    Fasting_Glucose: float
    HbA1c: float
    Cholesterol: float
    Triglycerides: float
    Serum_Albumin: float
    Total_Protein: float
    Diabetes: int  # 1 for Yes, 0 for No
    Hypertension: int
    Smoking_Status: int
    Family_History_Kidney: int

@app.post("/predict")
def predict(data: KidneyData):
    if model is None or encoder is None:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")
    
    # Create DataFrame for prediction - ensure ORDER matches the 35 features exactly
    df = pd.DataFrame([data.model_dump()])
    
    try:
        prediction = model.predict(df)
        
        # Determine predicted class text
        if hasattr(encoder, 'inverse_transform'):
            predicted_class = encoder.inverse_transform(prediction)[0]
        elif hasattr(encoder, 'classes_'):
            predicted_class = encoder.classes_[int(prediction[0])]
        else:
            predicted_class = str(prediction[0])
            
        # Clean up encoding characters
        predicted_class = str(predicted_class).replace("12", "1-2").replace("1?2", "1-2")
        
        return {
            "prediction": int(prediction[0]),
            "predicted_condition": predicted_class
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/")
def read_root():
    return {"message": "Welcome to Kidney Disease Prediction API"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8010)
