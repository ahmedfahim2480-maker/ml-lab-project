import React, { useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Award,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  Database,
  Download,
  FileSpreadsheet,
  FlaskConical,
  Loader2,
  Play,
  SlidersHorizontal,
  Sparkles,
  TableProperties,
  Upload,
} from "lucide-react";
import { BarChart } from "./components/BarChart";
import {
  inspectDatasetFile,
  predictTestDatasetRequest,
  trainModelsRequest,
} from "./services/api";
import type {
  DatasetOverview,
  ModelMetrics,
  PredictResponse,
  TaskType,
  TrainResponse,
} from "./types/ml";

function base64ToBlob(base64: string, mimeType = "application/octet-stream"): Blob {
  const byteChars = atob(base64);
  const byteNumbers = new Array(byteChars.length);
  for (let i = 0; i < byteChars.length; i++) {
    byteNumbers[i] = byteChars.charCodeAt(i);
  }
  return new Blob([new Uint8Array(byteNumbers)], { type: mimeType });
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

const CLASSIFICATION_MODELS = [
  "Logistic Regression",
  "Decision Tree Classifier",
  "Random Forest Classifier",
  "K-Nearest Neighbors",
  "Support Vector Machine",
  "Gradient Boosting Classifier",
];

const REGRESSION_MODELS = [
  "Linear Regression",
  "Decision Tree Regressor",
  "Random Forest Regressor",
  "Gradient Boosting Regressor",
  "Support Vector Regressor",
];

interface SectionCardProps {
  number: number;
  title: string;
  subtitle: string;
  icon: React.ReactNode;
  children: React.ReactNode;
}

const SectionCard: React.FC<SectionCardProps> = ({
  number,
  title,
  subtitle,
  icon,
  children,
}) => (
  <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
    <div className="mb-5 flex items-start gap-3 border-b border-slate-100 pb-4">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#0F294A] text-white">
        {icon}
      </div>
      <div>
        <div className="flex items-center gap-2">
          <span className="rounded bg-sky-100 px-2 py-0.5 text-xs font-semibold text-[#0F294A]">
            Step {number}
          </span>
          <h2 className="text-lg font-semibold text-[#0F294A]">{title}</h2>
        </div>
        <p className="mt-0.5 text-sm text-slate-500">{subtitle}</p>
      </div>
    </div>
    {children}
  </section>
);

export function App() {
  // 1 & 2. Dataset Upload & Overview
  const [trainFile, setTrainFile] = useState<File | null>(null);
  const [overview, setOverview] = useState<DatasetOverview | null>(null);
  const [isInspecting, setIsInspecting] = useState(false);
  const [isDraggingTrain, setIsDraggingTrain] = useState(false);

  // 3. Data Preprocessing configuration
  const [missingNumericStrategy, setMissingNumericStrategy] = useState<
    "median" | "mean" | "drop"
  >("median");
  const [missingCategoricalStrategy, setMissingCategoricalStrategy] = useState<
    "most_frequent" | "constant" | "drop"
  >("most_frequent");
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [scaleFeatures, setScaleFeatures] = useState(true);

  // 4. Variable Selection & ML Task
  const [targetColumn, setTargetColumn] = useState<string>("");
  const [featureColumns, setFeatureColumns] = useState<string[]>([]);
  const [taskType, setTaskType] = useState<TaskType>("classification");

  // 5, 6, 7. Model Training & Results
  const [testSize, setTestSize] = useState<number>(0.2);
  const [isTraining, setIsTraining] = useState(false);
  const [trainResult, setTrainResult] = useState<TrainResponse | null>(null);
  const [modelBlob, setModelBlob] = useState<Blob | null>(null);

  // 8 & 9. Test Dataset Prediction & Submission
  const [testFile, setTestFile] = useState<File | null>(null);
  const [isDraggingTest, setIsDraggingTest] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictResult, setPredictResult] = useState<PredictResponse | null>(null);

  // Notifications
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);

  const trainInputRef = useRef<HTMLInputElement | null>(null);
  const testInputRef = useRef<HTMLInputElement | null>(null);

  const selectedTargetInfo = useMemo(() => {
    if (!overview || !targetColumn) return null;
    return overview.columns.find((c) => c.name === targetColumn) ?? null;
  }, [overview, targetColumn]);

  const availableFeatures = useMemo(() => {
    if (!overview) return [];
    return overview.column_names.filter((col) => col !== targetColumn);
  }, [overview, targetColumn]);

  const handleTrainFileUpload = async (file: File) => {
    setErrorMessage(null);
    setSuccessMessage(null);

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setErrorMessage("Invalid file format. Please upload a .csv file.");
      return;
    }

    setIsInspecting(true);
    try {
      const data = await inspectDatasetFile(file);
      setTrainFile(file);
      setOverview(data);

      // Default target to last column and features to all remaining columns
      const defaultTarget = data.column_names[data.column_names.length - 1] ?? "";
      const targetColInfo = data.columns.find((c) => c.name === defaultTarget);
      setTargetColumn(defaultTarget);
      setFeatureColumns(data.column_names.filter((c) => c !== defaultTarget));
      setTaskType(targetColInfo?.suggested_task ?? "classification");

      // Reset downstream results when a new dataset is uploaded
      setTrainResult(null);
      setModelBlob(null);
      setTestFile(null);
      setPredictResult(null);
      setSuccessMessage(
        `Loaded "${data.filename}" (${data.total_rows} rows, ${data.total_columns} columns).`
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to inspect CSV file."
      );
    } finally {
      setIsInspecting(false);
    }
  };

  const handleTargetChange = (newTarget: string) => {
    setTargetColumn(newTarget);
    // Ensure target column is never included in independent variables (X)
    setFeatureColumns((prev) => {
      const filtered = prev.filter((c) => c !== newTarget);
      if (filtered.length === 0 && overview) {
        return overview.column_names.filter((c) => c !== newTarget);
      }
      return filtered;
    });
    const info = overview?.columns.find((c) => c.name === newTarget);
    if (info) {
      setTaskType(info.suggested_task);
    }
    setTrainResult(null);
    setModelBlob(null);
    setPredictResult(null);
  };

  const toggleFeature = (col: string) => {
    if (col === targetColumn) return;
    setFeatureColumns((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleTrainModels = async () => {
    setErrorMessage(null);
    setSuccessMessage(null);

    if (!trainFile || !overview) {
      setErrorMessage("Please upload a training CSV dataset in Step 1 first.");
      return;
    }
    if (!targetColumn) {
      setErrorMessage("Please select a Dependent Variable (Y) in Step 4.");
      return;
    }
    if (featureColumns.length === 0) {
      setErrorMessage(
        "Please select at least one Independent Variable (X) in Step 4."
      );
      return;
    }

    setIsTraining(true);
    setTrainResult(null);
    setModelBlob(null);
    setPredictResult(null);

    try {
      const response = await trainModelsRequest({
        file: trainFile,
        targetColumn,
        featureColumns,
        taskType,
        testSize,
        missingNumericStrategy,
        missingCategoricalStrategy,
        removeDuplicates,
        scaleFeatures,
      });

      setTrainResult(response);
      setModelBlob(base64ToBlob(response.model_base64));
      setSuccessMessage(
        `Training complete! Best model: ${response.best_model.model_name} (${response.best_model.metric_label}: ${response.best_model.score ?? "N/A"}).`
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Model training failed."
      );
    } finally {
      setIsTraining(false);
    }
  };

  const handleDownloadModel = () => {
    if (!modelBlob || !trainResult) return;
    triggerBlobDownload(modelBlob, trainResult.best_model.filename);
  };

  const handleTestFileSelected = (file: File) => {
    setErrorMessage(null);
    setSuccessMessage(null);
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setErrorMessage("Invalid test file format. Please upload a .csv file.");
      return;
    }
    setTestFile(file);
    setPredictResult(null);
  };

  const handleGeneratePredictions = async () => {
    setErrorMessage(null);
    setSuccessMessage(null);

    if (!modelBlob) {
      setErrorMessage(
        "No trained model found. Please train models first in Step 5."
      );
      return;
    }
    if (!testFile) {
      setErrorMessage("Please upload a Test Dataset CSV in Step 8.");
      return;
    }

    setIsPredicting(true);
    try {
      const response = await predictTestDatasetRequest(testFile, modelBlob);
      setPredictResult(response);
      setSuccessMessage(
        `Generated ${response.total_rows} predictions using ${response.model_name}.`
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to generate predictions."
      );
    } finally {
      setIsPredicting(false);
    }
  };

  const handleDownloadPredictions = () => {
    if (!predictResult) return;
    const csvBlob = new Blob([predictResult.csv_content], {
      type: "text/csv;charset=utf-8;",
    });
    triggerBlobDownload(csvBlob, "predictions_submission.csv");
  };

  const modelsToTrain =
    taskType === "classification" ? CLASSIFICATION_MODELS : REGRESSION_MODELS;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="border-b border-slate-200 bg-[#0F294A] text-white shadow-sm">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-5 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-sky-500/20 text-sky-300">
              <FlaskConical className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight">ML Lab Studio</h1>
              <p className="text-xs text-sky-200">
                Single-Page Supervised Machine Learning Workbench
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs text-sky-100">
            <span className="rounded-full bg-white/10 px-3 py-1">
              Classification &amp; Regression
            </span>
            <span className="rounded-full bg-white/10 px-3 py-1">
              Scikit-learn + Joblib
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6">
        {/* Global Status Alerts */}
        {errorMessage && (
          <div className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800 shadow-sm">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div className="flex-1">
              <p className="font-semibold">Error</p>
              <p>{errorMessage}</p>
            </div>
          </div>
        )}

        {successMessage && (
          <div className="flex items-start gap-3 rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-900 shadow-sm">
            <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
            <div className="flex-1">
              <p className="font-semibold">Status</p>
              <p>{successMessage}</p>
            </div>
          </div>
        )}

        {/* 1. Dataset Upload */}
        <SectionCard
          number={1}
          title="Dataset Upload"
          subtitle="Upload a CSV dataset to inspect its structure and begin the machine learning workflow."
          icon={<Upload className="h-5 w-5" />}
        >
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingTrain(true);
            }}
            onDragLeave={() => setIsDraggingTrain(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDraggingTrain(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void handleTrainFileUpload(file);
            }}
            onClick={() => trainInputRef.current?.click()}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
              isDraggingTrain
                ? "border-sky-500 bg-sky-50"
                : "border-slate-300 bg-slate-50 hover:border-[#0F294A] hover:bg-sky-50/40"
            }`}
          >
            <input
              ref={trainInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleTrainFileUpload(file);
                e.target.value = "";
              }}
            />
            {isInspecting ? (
              <div className="flex flex-col items-center gap-2 text-[#0F294A]">
                <Loader2 className="h-8 w-8 animate-spin text-sky-600" />
                <p className="text-sm font-medium">Validating and inspecting CSV...</p>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-2">
                <FileSpreadsheet className="h-9 w-9 text-[#0F294A]" />
                <p className="text-sm font-semibold text-[#0F294A]">
                  Drag and drop your CSV file here, or click to browse
                </p>
                <p className="text-xs text-slate-500">
                  Supports standard comma-separated (.csv) datasets with header row
                </p>
                {trainFile && (
                  <span className="mt-2 inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-medium text-[#0F294A]">
                    <CheckCircle2 className="h-3.5 w-3.5 text-sky-700" />
                    Current file: {trainFile.name}
                  </span>
                )}
              </div>
            )}
          </div>
        </SectionCard>

        {/* 2. Dataset Overview */}
        <SectionCard
          number={2}
          title="Dataset Overview"
          subtitle="Inspect dataset dimensions, column types, missing values, duplicate rows, and the first 5 records."
          icon={<Database className="h-5 w-5" />}
        >
          {!overview ? (
            <p className="text-sm text-slate-500">
              Upload a CSV dataset in Step 1 to view its summary and preview.
            </p>
          ) : (
            <div className="space-y-6">
              {/* Summary Metrics */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Filename</p>
                  <p className="mt-1 truncate text-sm font-semibold text-[#0F294A]">
                    {overview.filename}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Total Rows</p>
                  <p className="mt-1 text-lg font-bold text-[#0F294A]">
                    {overview.total_rows}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Total Columns</p>
                  <p className="mt-1 text-lg font-bold text-[#0F294A]">
                    {overview.total_columns}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Missing Values</p>
                  <p className="mt-1 text-lg font-bold text-amber-700">
                    {overview.total_missing}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Duplicate Rows</p>
                  <p className="mt-1 text-lg font-bold text-amber-700">
                    {overview.duplicate_rows}
                  </p>
                </div>
              </div>

              {/* Column Details */}
              <div>
                <h3 className="mb-2 text-sm font-semibold text-[#0F294A]">
                  Columns &amp; Missing Value Counts
                </h3>
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2 font-semibold">Column Name</th>
                        <th className="px-3 py-2 font-semibold">Data Type</th>
                        <th className="px-3 py-2 font-semibold">Category</th>
                        <th className="px-3 py-2 font-semibold">Unique Values</th>
                        <th className="px-3 py-2 font-semibold">Missing Count</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white">
                      {overview.columns.map((col) => (
                        <tr key={col.name}>
                          <td className="px-3 py-2 font-medium text-slate-900">
                            {col.name}
                          </td>
                          <td className="px-3 py-2 font-mono text-slate-600">
                            {col.dtype}
                          </td>
                          <td className="px-3 py-2">
                            <span
                              className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                                col.inferred_type === "numeric"
                                  ? "bg-sky-100 text-[#0F294A]"
                                  : "bg-slate-100 text-slate-700"
                              }`}
                            >
                              {col.inferred_type}
                            </span>
                          </td>
                          <td className="px-3 py-2 text-slate-700">{col.unique_count}</td>
                          <td className="px-3 py-2">
                            <span
                              className={
                                col.missing_count > 0
                                  ? "font-semibold text-amber-700"
                                  : "text-slate-500"
                              }
                            >
                              {col.missing_count}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* First 5 Rows Preview */}
              <div>
                <h3 className="mb-2 text-sm font-semibold text-[#0F294A]">
                  First 5 Rows Preview
                </h3>
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        {overview.column_names.map((col) => (
                          <th key={col} className="whitespace-nowrap px-3 py-2 font-semibold">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white">
                      {overview.preview.map((row, idx) => (
                        <tr key={idx}>
                          {overview.column_names.map((col) => (
                            <td
                              key={col}
                              className="whitespace-nowrap px-3 py-2 text-slate-700"
                            >
                              {row[col] === null || row[col] === undefined ? (
                                <span className="italic text-slate-400">null</span>
                              ) : (
                                String(row[col])
                              )}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </SectionCard>

        {/* 3. Data Preprocessing */}
        <SectionCard
          number={3}
          title="Data Preprocessing"
          subtitle="Configure how missing values, duplicate rows, categorical encoding, and numerical scaling are handled."
          icon={<SlidersHorizontal className="h-5 w-5" />}
        >
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700">
                  Numerical Missing Values
                </label>
                <select
                  value={missingNumericStrategy}
                  onChange={(e) =>
                    setMissingNumericStrategy(
                      e.target.value as "median" | "mean" | "drop"
                    )
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 focus:border-[#0F294A] focus:outline-none"
                >
                  <option value="median">Impute with Median</option>
                  <option value="mean">Impute with Mean</option>
                  <option value="drop">Drop Rows with Missing</option>
                </select>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700">
                  Categorical Missing Values
                </label>
                <select
                  value={missingCategoricalStrategy}
                  onChange={(e) =>
                    setMissingCategoricalStrategy(
                      e.target.value as "most_frequent" | "constant" | "drop"
                    )
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 focus:border-[#0F294A] focus:outline-none"
                >
                  <option value="most_frequent">Impute with Most Frequent</option>
                  <option value="constant">Fill with &quot;Missing&quot;</option>
                  <option value="drop">Drop Rows with Missing</option>
                </select>
              </div>

              <label className="flex cursor-pointer items-center gap-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2.5">
                <input
                  type="checkbox"
                  checked={removeDuplicates}
                  onChange={(e) => setRemoveDuplicates(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 text-[#0F294A]"
                />
                <div>
                  <p className="text-sm font-medium text-slate-800">
                    Remove Duplicates
                  </p>
                  <p className="text-xs text-slate-500">Drop exact duplicate rows</p>
                </div>
              </label>

              <label className="flex cursor-pointer items-center gap-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2.5">
                <input
                  type="checkbox"
                  checked={scaleFeatures}
                  onChange={(e) => setScaleFeatures(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 text-[#0F294A]"
                />
                <div>
                  <p className="text-sm font-medium text-slate-800">
                    Scale Numeric Features
                  </p>
                  <p className="text-xs text-slate-500">
                    StandardScaler (fit on train only)
                  </p>
                </div>
              </label>
            </div>

            <div className="rounded-lg border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-[#0F294A]">
              <strong>Data Leakage Prevention:</strong> Imputers, OneHotEncoder for
              categorical columns, and StandardScaler for numerical columns are wrapped
              inside a Scikit-learn <code className="font-mono">Pipeline</code> and
              fitted <strong>only on the training split</strong>.
            </div>

            {trainResult && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                <h4 className="mb-3 text-sm font-semibold text-[#0F294A]">
                  Preprocessing Summary
                </h4>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-md bg-white p-3 shadow-xs">
                    <p className="text-xs text-slate-500">Original Rows</p>
                    <p className="mt-1 text-base font-bold text-[#0F294A]">
                      {trainResult.preprocessing_summary.total_original_rows}
                    </p>
                  </div>
                  <div className="rounded-md bg-white p-3 shadow-xs">
                    <p className="text-xs text-slate-500">Duplicates Removed</p>
                    <p className="mt-1 text-base font-bold text-[#0F294A]">
                      {trainResult.preprocessing_summary.duplicates_removed}
                    </p>
                  </div>
                  <div className="rounded-md bg-white p-3 shadow-xs">
                    <p className="text-xs text-slate-500">Missing Values Handled</p>
                    <p className="mt-1 text-base font-bold text-[#0F294A]">
                      {trainResult.preprocessing_summary.missing_values_handled}
                    </p>
                  </div>
                  <div className="rounded-md bg-white p-3 shadow-xs">
                    <p className="text-xs text-slate-500">Final Dataset Size</p>
                    <p className="mt-1 text-base font-bold text-emerald-700">
                      {trainResult.preprocessing_summary.final_dataset_size} rows
                    </p>
                  </div>
                </div>
                <p className="mt-3 text-xs text-slate-600">
                  Split: {trainResult.preprocessing_summary.train_rows} training rows /{" "}
                  {trainResult.preprocessing_summary.test_rows} testing rows
                  {trainResult.preprocessing_summary.stratified_split
                    ? " (Stratified)"
                    : ""}
                  . Numeric features:{" "}
                  {trainResult.preprocessing_summary.numeric_features.length}, Categorical
                  features:{" "}
                  {trainResult.preprocessing_summary.categorical_features.length}.
                </p>
              </div>
            )}
          </div>
        </SectionCard>

        {/* 4. Variable Selection */}
        <SectionCard
          number={4}
          title="Variable Selection"
          subtitle="Select Dependent Variable (Y), confirm or override the ML task type, and choose Independent Variables (X)."
          icon={<TableProperties className="h-5 w-5" />}
        >
          {!overview ? (
            <p className="text-sm text-slate-500">
              Upload a dataset in Step 1 to select target and feature variables.
            </p>
          ) : (
            <div className="space-y-6">
              <div className="grid gap-6 md:grid-cols-2">
                {/* Target Variable (Y) */}
                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-[#0F294A]">
                    Dependent Variable (Y) — Target Column
                  </label>
                  <select
                    value={targetColumn}
                    onChange={(e) => handleTargetChange(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-[#0F294A] focus:outline-none"
                  >
                    {overview.column_names.map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                  </select>
                  {selectedTargetInfo && (
                    <p className="text-xs text-slate-500">
                      Type: <span className="font-mono">{selectedTargetInfo.dtype}</span>{" "}
                      • Unique values: {selectedTargetInfo.unique_count}
                    </p>
                  )}
                </div>

                {/* Task Type Identification + Manual Override */}
                <div className="space-y-2">
                  <label className="block text-sm font-semibold text-[#0F294A]">
                    Machine Learning Task (Confirm or Override)
                  </label>
                  <div className="grid grid-cols-2 gap-3">
                    <button
                      type="button"
                      onClick={() => setTaskType("classification")}
                      className={`rounded-lg border px-4 py-2 text-sm font-semibold transition-colors ${
                        taskType === "classification"
                          ? "border-[#0F294A] bg-[#0F294A] text-white"
                          : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      Classification
                    </button>
                    <button
                      type="button"
                      onClick={() => setTaskType("regression")}
                      className={`rounded-lg border px-4 py-2 text-sm font-semibold transition-colors ${
                        taskType === "regression"
                          ? "border-[#0F294A] bg-[#0F294A] text-white"
                          : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      Regression
                    </button>
                  </div>
                  {selectedTargetInfo && (
                    <p className="text-xs text-sky-800">
                      Suggested:{" "}
                      <strong className="capitalize">
                        {selectedTargetInfo.suggested_task}
                      </strong>{" "}
                      — {selectedTargetInfo.task_reason}
                    </p>
                  )}
                </div>
              </div>

              {/* Independent Variables (X) */}
              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <label className="text-sm font-semibold text-[#0F294A]">
                    Independent Variables (X) — Input Features ({featureColumns.length}{" "}
                    selected)
                  </label>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setFeatureColumns(availableFeatures)}
                      className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Select All
                    </button>
                    <button
                      type="button"
                      onClick={() => setFeatureColumns([])}
                      className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Clear All
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-4">
                  {availableFeatures.map((col) => {
                    const checked = featureColumns.includes(col);
                    return (
                      <label
                        key={col}
                        className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                          checked
                            ? "border-sky-400 bg-sky-50 text-[#0F294A]"
                            : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleFeature(col)}
                          className="h-3.5 w-3.5 rounded border-slate-300 text-[#0F294A]"
                        />
                        <span className="truncate">{col}</span>
                      </label>
                    );
                  })}
                </div>
              </div>

              {/* Clear Summary of Selected Variables */}
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
                <span className="font-semibold text-[#0F294A]">Selected Target (Y):</span>{" "}
                <span className="rounded bg-navy-100 font-mono font-semibold text-[#0F294A]">
                  {targetColumn}
                </span>{" "}
                |{" "}
                <span className="font-semibold text-[#0F294A]">
                  Selected Features (X):
                </span>{" "}
                {featureColumns.length > 0 ? featureColumns.join(", ") : "None selected"}
              </div>
            </div>
          )}
        </SectionCard>

        {/* 5. Model Training */}
        <SectionCard
          number={5}
          title="Model Training"
          subtitle="Configure train/test split ratio and train all suitable machine learning algorithms."
          icon={<BrainCircuit className="h-5 w-5" />}
        >
          <div className="space-y-5">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
              <div className="w-full sm:max-w-xs">
                <label className="mb-1.5 block text-xs font-semibold text-slate-700">
                  Train / Test Split Ratio ({Math.round((1 - testSize) * 100)}% Train /{" "}
                  {Math.round(testSize * 100)}% Test)
                </label>
                <input
                  type="range"
                  min={0.1}
                  max={0.4}
                  step={0.05}
                  value={testSize}
                  onChange={(e) => setTestSize(parseFloat(e.target.value))}
                  className="w-full accent-[#0F294A]"
                />
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>90/10</span>
                  <span>80/20 (Default)</span>
                  <span>60/40</span>
                </div>
              </div>

              <button
                type="button"
                disabled={!overview || isTraining}
                onClick={() => void handleTrainModels()}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0F294A] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#163a66] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isTraining ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Training Models...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Train &amp; Evaluate Models
                  </>
                )}
              </button>
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Algorithms for{" "}
                {taskType === "classification" ? "Classification" : "Regression"}
              </p>
              <div className="flex flex-wrap gap-2">
                {modelsToTrain.map((name) => {
                  const resultEntry = trainResult?.results.find(
                    (r) => r.model_name === name
                  );
                  return (
                    <span
                      key={name}
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
                        resultEntry?.status === "Trained"
                          ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                          : resultEntry?.status === "Failed"
                            ? "border-red-200 bg-red-50 text-red-700"
                            : "border-slate-200 bg-white text-slate-700"
                      }`}
                    >
                      {isTraining ? (
                        <Loader2 className="h-3 w-3 animate-spin text-sky-600" />
                      ) : resultEntry?.status === "Trained" ? (
                        <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                      ) : null}
                      {name}
                    </span>
                  );
                })}
              </div>
            </div>
          </div>
        </SectionCard>

        {/* 6. Model Performance Comparison */}
        <SectionCard
          number={6}
          title="Model Performance Comparison"
          subtitle="Compare evaluation metrics across all trained models and inspect the primary selection criterion."
          icon={<BarChart3 className="h-5 w-5" />}
        >
          {!trainResult ? (
            <p className="text-sm text-slate-500">
              Train models in Step 5 to view the performance comparison table and chart.
            </p>
          ) : (
            <div className="space-y-5">
              <div className="rounded-lg border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-[#0F294A]">
                <strong>Primary Evaluation Metric ({trainResult.primary_metric_label}):</strong>{" "}
                {trainResult.selection_explanation}
              </div>

              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-4 py-3 font-semibold">Model</th>
                      <th className="px-4 py-3 font-semibold">Status</th>
                      {trainResult.task_type === "classification" ? (
                        <>
                          <th className="px-4 py-3 font-semibold">Accuracy</th>
                          <th className="px-4 py-3 font-semibold">Precision</th>
                          <th className="px-4 py-3 font-semibold">Recall</th>
                          <th className="px-4 py-3 font-semibold">F1-Score</th>
                          <th className="px-4 py-3 font-semibold">ROC-AUC</th>
                        </>
                      ) : (
                        <>
                          <th className="px-4 py-3 font-semibold">MAE</th>
                          <th className="px-4 py-3 font-semibold">MSE</th>
                          <th className="px-4 py-3 font-semibold">RMSE</th>
                          <th className="px-4 py-3 font-semibold">R² Score</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {trainResult.results.map((r) => (
                      <tr
                        key={r.model_name}
                        className={r.is_best ? "bg-sky-50/70 font-medium" : ""}
                      >
                        <td className="px-4 py-3 text-slate-900">
                          <div className="flex items-center gap-2">
                            <span>{r.model_name}</span>
                            {r.is_best && (
                              <span className="rounded bg-[#0F294A] px-2 py-0.5 text-[10px] font-semibold text-white">
                                BEST
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-4 py-3">
                          {r.status === "Trained" ? (
                            <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-medium text-emerald-800">
                              Trained
                            </span>
                          ) : (
                            <span
                              title={r.error ?? "Training error"}
                              className="rounded-full bg-red-100 px-2 py-0.5 text-[11px] font-medium text-red-700"
                            >
                              Failed
                            </span>
                          )}
                        </td>
                        {trainResult.task_type === "classification" ? (
                          <>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.accuracy?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.precision?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.recall?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono font-semibold text-[#0F294A]">
                              {r.metrics.f1_score?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.roc_auc !== null &&
                              r.metrics.roc_auc !== undefined
                                ? r.metrics.roc_auc.toFixed(4)
                                : "N/A"}
                            </td>
                          </>
                        ) : (
                          <>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.mae?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.mse?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {r.metrics.rmse?.toFixed(4) ?? "—"}
                            </td>
                            <td className="px-4 py-3 font-mono font-semibold text-[#0F294A]">
                              {r.metrics.r2_score?.toFixed(4) ?? "—"}
                            </td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <BarChart
                results={trainResult.results}
                primaryMetric={trainResult.primary_metric as keyof ModelMetrics}
                metricLabel={trainResult.primary_metric_label}
              />
            </div>
          )}
        </SectionCard>

        {/* 7. Best Model Selection */}
        <SectionCard
          number={7}
          title="Best Model Selection"
          subtitle="Automatically selected best model with its fitted preprocessing pipeline saved via Joblib."
          icon={<Award className="h-5 w-5" />}
        >
          {!trainResult ? (
            <p className="text-sm text-slate-500">
              Complete model training in Step 5 to view and download the best model.
            </p>
          ) : (
            <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-slate-50 p-5 sm:flex-row sm:items-center sm:justify-between">
              <div className="grid flex-1 grid-cols-2 gap-4 sm:grid-cols-4">
                <div>
                  <p className="text-xs text-slate-500">Best Model Name</p>
                  <p className="mt-1 text-sm font-bold text-[#0F294A]">
                    {trainResult.best_model.model_name}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-500">
                    {trainResult.best_model.metric_label}
                  </p>
                  <p className="mt-1 font-mono text-sm font-bold text-emerald-700">
                    {trainResult.best_model.score?.toFixed(4) ?? "N/A"}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-500">Model Type</p>
                  <p className="mt-1 font-mono text-xs font-semibold text-slate-800">
                    {trainResult.best_model.model_type}
                  </p>
                </div>
                <div>
                  <p className="text-xs text-slate-500">Training Status</p>
                  <p className="mt-1 text-xs font-semibold text-emerald-700">
                    {trainResult.best_model.status}
                  </p>
                </div>
              </div>

              <button
                type="button"
                onClick={handleDownloadModel}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-[#0F294A] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#163a66]"
              >
                <Download className="h-4 w-4" />
                Download Best Model (.joblib)
              </button>
            </div>
          )}
        </SectionCard>

        {/* 8. Test Dataset Prediction */}
        <SectionCard
          number={8}
          title="Test Dataset Prediction"
          subtitle="Upload a separate Test Dataset CSV to generate predictions using the saved Joblib pipeline."
          icon={<Sparkles className="h-5 w-5" />}
        >
          {!trainResult ? (
            <p className="text-sm text-slate-500">
              Train and save a best model first before uploading a Test Dataset CSV.
            </p>
          ) : (
            <div className="space-y-5">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDraggingTest(true);
                }}
                onDragLeave={() => setIsDraggingTest(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDraggingTest(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) handleTestFileSelected(file);
                }}
                onClick={() => testInputRef.current?.click()}
                className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
                  isDraggingTest
                    ? "border-sky-500 bg-sky-50"
                    : "border-slate-300 bg-slate-50 hover:border-[#0F294A] hover:bg-sky-50/40"
                }`}
              >
                <input
                  ref={testInputRef}
                  type="file"
                  accept=".csv,text/csv"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) handleTestFileSelected(file);
                    e.target.value = "";
                  }}
                />
                <div className="flex flex-col items-center gap-1.5">
                  <Upload className="h-7 w-7 text-[#0F294A]" />
                  <p className="text-sm font-semibold text-[#0F294A]">
                    Upload Test Dataset (.csv)
                  </p>
                  <p className="text-xs text-slate-500">
                    Required feature columns: {featureColumns.join(", ")}
                  </p>
                  {testFile && (
                    <span className="mt-1 inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-medium text-[#0F294A]">
                      <CheckCircle2 className="h-3.5 w-3.5 text-sky-700" />
                      Selected: {testFile.name}
                    </span>
                  )}
                </div>
              </div>

              <div className="flex justify-end">
                <button
                  type="button"
                  disabled={!testFile || isPredicting}
                  onClick={() => void handleGeneratePredictions()}
                  className="inline-flex items-center gap-2 rounded-lg bg-[#0F294A] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#163a66] disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isPredicting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Generating Predictions...
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-4 w-4" />
                      Generate Predictions
                    </>
                  )}
                </button>
              </div>

              {predictResult && (
                <div className="space-y-4">
                  {predictResult.evaluation_metrics && (
                    <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4">
                      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-emerald-900">
                        Test Set Evaluation (Actual Target Column Detected)
                      </h4>
                      <div className="flex flex-wrap gap-4 text-xs text-emerald-900">
                        {Object.entries(predictResult.evaluation_metrics).map(
                          ([key, val]) =>
                            val !== null && val !== undefined ? (
                              <div key={key} className="rounded bg-white px-3 py-1.5">
                                <span className="font-semibold uppercase">{key}: </span>
                                <span className="font-mono">{val.toFixed(4)}</span>
                              </div>
                            ) : null
                        )}
                      </div>
                    </div>
                  )}

                  <div>
                    <h4 className="mb-2 text-sm font-semibold text-[#0F294A]">
                      Prediction Results Preview (Showing{" "}
                      {Math.min(50, predictResult.total_rows)} of{" "}
                      {predictResult.total_rows} rows)
                    </h4>
                    <div className="overflow-x-auto rounded-lg border border-slate-200">
                      <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                        <thead className="bg-slate-50 text-slate-600">
                          <tr>
                            {predictResult.columns.map((col) => (
                              <th
                                key={col}
                                className={`whitespace-nowrap px-3 py-2 font-semibold ${
                                  col === "Prediction"
                                    ? "bg-sky-100 text-[#0F294A]"
                                    : ""
                                }`}
                              >
                                {col}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 bg-white">
                          {predictResult.preview.map((row, idx) => (
                            <tr key={idx}>
                              {predictResult.columns.map((col) => (
                                <td
                                  key={col}
                                  className={`whitespace-nowrap px-3 py-2 ${
                                    col === "Prediction"
                                      ? "bg-sky-50/60 font-mono font-semibold text-[#0F294A]"
                                      : "text-slate-700"
                                  }`}
                                >
                                  {row[col] === null || row[col] === undefined
                                    ? "null"
                                    : String(row[col])}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </SectionCard>

        {/* 9. Download Submission */}
        <SectionCard
          number={9}
          title="Download Submission"
          subtitle="Export the final predictions CSV file ready for university lab submission."
          icon={<Download className="h-5 w-5" />}
        >
          {!predictResult ? (
            <p className="text-sm text-slate-500">
              Generate predictions on a Test Dataset in Step 8 to download your submission
              CSV.
            </p>
          ) : (
            <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-slate-50 p-5 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="text-sm font-semibold text-[#0F294A]">
                  predictions_submission.csv Ready
                </p>
                <p className="mt-0.5 text-xs text-slate-600">
                  Contains {predictResult.total_rows} test rows with the{" "}
                  <code className="font-mono font-semibold">Prediction</code> column
                  generated by <strong>{predictResult.model_name}</strong>.
                </p>
              </div>
              <button
                type="button"
                onClick={handleDownloadPredictions}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-[#0F294A] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#163a66]"
              >
                <Download className="h-4 w-4" />
                Download Predictions CSV
              </button>
            </div>
          )}
        </SectionCard>
      </main>
    </div>
  );
}

export default App;
