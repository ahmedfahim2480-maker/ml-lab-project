import json
import os
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.ml_pipeline import (
    inspect_dataset,
    predict_test_dataset,
    read_csv_bytes,
    train_and_evaluate,
)

is_production = os.getenv("VERCEL") == "1"

app = FastAPI(
    title="ML Lab Project API",
    description="FastAPI backend for CSV inspection, preprocessing, ML training, Joblib export, and test prediction.",
    version="1.0.0",
    docs_url=None if is_production else "/api/docs",
    redoc_url=None if is_production else "/api/redoc",
    openapi_url=None if is_production else "/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/inspect")
async def inspect_csv(file: UploadFile = File(...)):
    filename = file.filename or "dataset.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a valid .csv file.",
        )

    try:
        file_bytes = await file.read()
        df = read_csv_bytes(file_bytes, filename=filename)
        return inspect_dataset(df, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to inspect dataset: {exc}"
        ) from exc


@app.post("/api/train")
async def train_models(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    feature_columns: str = Form(...),
    task_type: str = Form(...),
    test_size: float = Form(0.2),
    missing_numeric_strategy: str = Form("median"),
    missing_categorical_strategy: str = Form("most_frequent"),
    remove_duplicates: bool = Form(True),
    scale_features: bool = Form(True),
):
    filename = file.filename or "dataset.csv"
    try:
        parsed_features: List[str] = json.loads(feature_columns)
        if not isinstance(parsed_features, list):
            raise ValueError("feature_columns must be a JSON array of column names.")
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400, detail="Invalid feature_columns format."
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        file_bytes = await file.read()
        df = read_csv_bytes(file_bytes, filename=filename)
        result = train_and_evaluate(
            df=df,
            target_column=target_column,
            feature_columns=parsed_features,
            task_type=task_type,
            test_size=test_size,
            missing_numeric_strategy=missing_numeric_strategy,
            missing_categorical_strategy=missing_categorical_strategy,
            remove_duplicates=remove_duplicates,
            scale_features=scale_features,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Model training failed: {exc}"
        ) from exc


@app.post("/api/predict")
async def predict_csv(
    test_file: UploadFile = File(...),
    model_file: UploadFile = File(...),
):
    test_filename = test_file.filename or "test.csv"
    if not test_filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid test file type. Please upload a .csv file.",
        )

    try:
        test_bytes = await test_file.read()
        model_bytes = await model_file.read()
        test_df = read_csv_bytes(test_bytes, filename=test_filename)
        return predict_test_dataset(test_df=test_df, model_bytes=model_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {exc}"
        ) from exc
