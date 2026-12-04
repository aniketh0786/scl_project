
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Crop Production Prediction API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model and feature names
model = joblib.load("model/rf_log_model_drop1.pkl")
model_features = joblib.load("model/model_features_drop1.pkl")


class CropInput(BaseModel):
    Crop: str
    Season: str
    State: str

    Area: float = Field(gt=0)
    Annual_Rainfall: float = Field(ge=0)
    Fertilizer: float = Field(ge=0)
    Pesticide: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Crop Production Prediction API is running"
    }


@app.post("/predict")
def predict(data: CropInput):

    try:
        input_df = pd.DataFrame([data.model_dump()])

        # Apply the same transformations used during training
        numeric_columns = [
            "Area",
            "Fertilizer",
            "Pesticide"
        ]

        for col in numeric_columns:
            input_df[col] = np.log1p(input_df[col])


        # One-hot encoding
        input_df = pd.get_dummies(
            input_df,
            columns=["Crop", "Season", "State"],
            drop_first=False
        )

        # Match training feature names and order
        input_df = input_df.reindex(
            columns=model_features,
            fill_value=0
        )

        # Predict total production
        prediction = np.expm1(model.predict(input_df))

        predicted_production = float(prediction[0])

        return {
            "predicted_Yield": predicted_production,
            "unit": "Tons"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.post("/compare-crops")
def compare_crops(data: CropInput):

    try:
        # Get crop names from training dataset
        crops = [
            "Rice",
            "Maize",
            "Cotton",
            "Wheat",
            "Urad",
            "Groundnut",
            "potato",
            "Bajra",
            "Ragi",
            "Jowar",
            "Onion",
            "Sunflower",
            "Tumeric",
            "Soyabean",
            "Ginger"
        ]

        results = []

        for crop in crops:

            # Create input for each crop
            crop_data = data.model_dump()
            crop_data["Crop"] = crop

            input_df = pd.DataFrame([crop_data])

            # Log transformation
            numeric_columns = [
                "Area",
                "Fertilizer",
                "Pesticide"
            ]

            for col in numeric_columns:
                input_df[col] = np.log1p(input_df[col])


           
            # One-hot encoding
            input_df = pd.get_dummies(
                input_df,
                columns=["Crop", "Season", "State"],
                drop_first=False
            )

            # Match training features
            input_df = input_df.reindex(
                columns=model_features,
                fill_value=0
            )

            # Predict production
            prediction = np.expm1(model.predict(input_df)[0])

            results.append({
                "crop": crop,
                "predicted_Yield": float(prediction)
            })

        # Sort from highest to lowest production
        results.sort(
            key=lambda x: x["predicted_Yield"],
            reverse=True
        )

        return {
            "top_recommendations": results[:3]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

