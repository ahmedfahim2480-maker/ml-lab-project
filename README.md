# ML Lab Studio (`ml-lab-project`)

A single-page Supervised Machine Learning web application built with **React + Vite + TypeScript + Tailwind CSS** on the frontend and **Python + FastAPI + Scikit-learn + Joblib** on the backend, structured for local execution and Vercel deployment.

## Project Structure

```text
ml-lab-project/
├── api/
│   └── index.py              # Vercel Python serverless entrypoint (exports FastAPI app)
├── backend/
│   ├── __init__.py
│   ├── main.py               # FastAPI routes (/api/health, /api/inspect, /api/train, /api/predict)
│   └── ml_pipeline.py        # CSV validation, preprocessing, training, evaluation, Joblib export
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── BarChart.tsx  # Model performance comparison chart
│   │   ├── services/
│   │   │   └── api.ts        # Backend API client
│   │   ├── types/
│   │   │   └── ml.ts         # TypeScript interfaces
│   │   ├── App.tsx           # Single-page 9-section ML Lab workflow
│   │   ├── index.css
│   │   └── main.tsx
│   ├── package.json
│   └── vite.config.ts
├── tests/
│   └── test_api.py           # End-to-end API tests
├── requirements.txt
├── vercel.json
└── README.md
```

## Installation Instructions

### 1. Backend Setup (Python 3.10+)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Frontend Setup (Node.js 18+)

```bash
cd frontend
npm install
```

## How to Run Locally

Open two terminals in the project root:

**Terminal 1 — Start FastAPI Backend (Port 8000):**
```bash
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 — Start React + Vite Frontend (Port 5173):**
```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

## Running Tests

```bash
python tests/test_api.py
```

## Machine Learning Workflow

The single-page application guides users through 9 sequential sections:

1. **Dataset Upload**: Drag-and-drop or browse to upload a `.csv` training dataset with file and format validation.
2. **Dataset Overview**: Displays filename, total rows and columns, column data types, missing value counts, duplicate row counts, and the first 5 rows.
3. **Data Preprocessing**: Configure missing value strategies (median/mean/drop for numeric, most frequent/constant/drop for categorical), duplicate row removal, and feature scaling. Preprocessing is wrapped inside a Scikit-learn `ColumnTransformer` + `Pipeline` fitted **only on the training split** to prevent data leakage.
4. **Variable Selection**: Choose the Dependent Variable (`Y`), review the automatic Classification vs. Regression suggestion (with manual override), and select Independent Variables (`X`), automatically excluding `Y`.
5. **Model Training**: Configure the train/test split ratio (default 80% / 20%, stratified for Classification when applicable) and train all suitable algorithms:
   - **Classification**: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, Gradient Boosting.
   - **Regression**: Linear Regression, Decision Tree, Random Forest, Gradient Boosting, Support Vector Regressor.
6. **Model Performance Comparison**: Displays a metrics table and bar chart (Accuracy, Precision, Recall, F1-Score, ROC-AUC for Classification; MAE, MSE, RMSE, R² Score for Regression).
7. **Best Model Selection**: Highlights the top model (weighted F1-Score for Classification, R² Score for Regression) and exports the complete fitted preprocessing + model pipeline as `best_model.joblib`.
8. **Test Dataset Prediction**: Upload a separate Test Dataset CSV (with or without target column). The backend loads `best_model.joblib`, validates required feature columns, applies the fitted pipeline, and displays the predictions table (plus evaluation metrics if actual target values are present).
9. **Download Submission**: Download `predictions_submission.csv` containing the original test rows and the `Prediction` column.

## Vercel Deployment Notes

- `vercel.json` builds `frontend/dist` and rewrites `/api/*` to `api/index.py`.
- Both training and test prediction pass the serialized `best_model.joblib` cleanly so the API remains stateless across serverless invocations.
- Note: Vercel Serverless Functions have a 4.5 MB request/response payload limit, so datasets and serialized models should stay within that limit when deployed on Vercel.
