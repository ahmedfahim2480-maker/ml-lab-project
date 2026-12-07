import base64
import io
import json
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.index import app  # noqa: E402

client = TestClient(app)


def run_tests():
    # 1. Health check
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}, r.text
    print("[PASS] /api/health")

    # 2. Classification dataset (with missing values, categorical feature, and duplicate row)
    clf_csv = (
        "age,income,city,purchased\n"
        "22,35000,Dhaka,No\n"
        "25,42000,Chittagong,No\n"
        "35,75000,Dhaka,Yes\n"
        "45,95000,Sylhet,Yes\n"
        "28,,Dhaka,No\n"
        "52,110000,,Yes\n"
        "33,68000,Chittagong,Yes\n"
        "23,37000,Dhaka,No\n"
        "41,88000,Sylhet,Yes\n"
        "29,48000,Chittagong,No\n"
        "38,82000,Dhaka,Yes\n"
        "22,35000,Dhaka,No\n"  # duplicate
        "47,105000,Sylhet,Yes\n"
        "26,41000,Dhaka,No\n"
    ).encode("utf-8")

    # Inspect
    r = client.post(
        "/api/inspect",
        files={"file": ("customers.csv", clf_csv, "text/csv")},
    )
    assert r.status_code == 200, r.text
    overview = r.json()
    assert overview["total_rows"] == 14
    assert overview["total_columns"] == 4
    assert overview["duplicate_rows"] == 1
    assert overview["total_missing"] == 2
    target_col = next(c for c in overview["columns"] if c["name"] == "purchased")
    assert target_col["suggested_task"] == "classification"
    print("[PASS] /api/inspect (Classification dataset)")

    # Train Classification (all 6 models)
    r = client.post(
        "/api/train",
        files={"file": ("customers.csv", clf_csv, "text/csv")},
        data={
            "target_column": "purchased",
            "feature_columns": json.dumps(["age", "income", "city"]),
            "task_type": "classification",
            "test_size": "0.2",
            "missing_numeric_strategy": "median",
            "missing_categorical_strategy": "most_frequent",
            "remove_duplicates": "true",
            "scale_features": "true",
        },
    )
    assert r.status_code == 200, r.text
    train_res = r.json()
    assert len(train_res["results"]) == 6
    assert train_res["preprocessing_summary"]["duplicates_removed"] == 1
    assert train_res["best_model"]["filename"] == "best_model.joblib"
    model_bytes = base64.b64decode(train_res["model_base64"])
    print(
        f"[PASS] /api/train (Classification) -> Best: {train_res['best_model']['model_name']} "
        f"(F1={train_res['best_model']['score']})"
    )

    # Predict on Test CSV WITHOUT target column
    test_clf_csv = (
        "age,income,city\n"
        "24,39000,Dhaka\n"
        "48,99000,Sylhet\n"
    ).encode("utf-8")
    r = client.post(
        "/api/predict",
        files={
            "test_file": ("test_customers.csv", test_clf_csv, "text/csv"),
            "model_file": ("best_model.joblib", model_bytes, "application/octet-stream"),
        },
    )
    assert r.status_code == 200, r.text
    pred_res = r.json()
    assert pred_res["total_rows"] == 2
    assert "Prediction" in pred_res["columns"]
    assert pred_res["has_actual_target"] is False
    print("[PASS] /api/predict (Classification test CSV without target)")

    # Predict with missing column error handling
    bad_test_csv = "age,income\n24,39000\n".encode("utf-8")
    r = client.post(
        "/api/predict",
        files={
            "test_file": ("bad_test.csv", bad_test_csv, "text/csv"),
            "model_file": ("best_model.joblib", model_bytes, "application/octet-stream"),
        },
    )
    assert r.status_code == 400
    assert "city" in r.json()["detail"]
    print("[PASS] /api/predict missing column validation")

    # 3. Regression dataset
    reg_csv = (
        "area_sqft,bedrooms,location,price\n"
        "1000,2,Urban,150000.5\n"
        "1200,3,Urban,185000.0\n"
        "850,2,Suburban,120000.25\n"
        "1500,3,Urban,230000.75\n"
        "1800,4,Suburban,260000.0\n"
        "2100,4,Urban,320000.5\n"
        "950,2,Rural,110000.0\n"
        "1400,3,Suburban,205000.0\n"
        "1650,4,Urban,275000.0\n"
        "1100,2,Suburban,160000.0\n"
        "2300,5,Urban,360000.0\n"
        "1300,3,Rural,170000.0\n"
    ).encode("utf-8")

    r = client.post(
        "/api/train",
        files={"file": ("housing.csv", reg_csv, "text/csv")},
        data={
            "target_column": "price",
            "feature_columns": json.dumps(["area_sqft", "bedrooms", "location"]),
            "task_type": "regression",
            "test_size": "0.2",
        },
    )
    assert r.status_code == 200, r.text
    reg_res = r.json()
    assert len(reg_res["results"]) == 5
    reg_model_bytes = base64.b64decode(reg_res["model_base64"])
    print(
        f"[PASS] /api/train (Regression) -> Best: {reg_res['best_model']['model_name']} "
        f"(R2={reg_res['best_model']['score']})"
    )

    # Predict on Regression Test CSV WITH target column (optional metrics)
    test_reg_csv = (
        "area_sqft,bedrooms,location,price\n"
        "1250,3,Urban,190000.0\n"
        "1750,4,Suburban,255000.0\n"
    ).encode("utf-8")
    r = client.post(
        "/api/predict",
        files={
            "test_file": ("test_housing.csv", test_reg_csv, "text/csv"),
            "model_file": ("best_model.joblib", reg_model_bytes, "application/octet-stream"),
        },
    )
    assert r.status_code == 200, r.text
    reg_pred = r.json()
    assert reg_pred["has_actual_target"] is True
    assert reg_pred["evaluation_metrics"] is not None
    out_df = pd.read_csv(io.StringIO(reg_pred["csv_content"]))
    assert "Prediction" in out_df.columns and len(out_df) == 2
    print("[PASS] /api/predict (Regression with optional test evaluation)")


if __name__ == "__main__":
    run_tests()
