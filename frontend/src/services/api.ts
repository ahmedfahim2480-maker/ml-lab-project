import type { DatasetOverview, PredictResponse, TaskType, TrainResponse } from "../types/ml";

async function handleApiResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) {
        message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // fallback to status text
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function inspectDatasetFile(file: File): Promise<DatasetOverview> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch("/api/inspect", {
    method: "POST",
    body: formData,
  });
  return handleApiResponse<DatasetOverview>(res);
}

export interface TrainConfig {
  file: File;
  targetColumn: string;
  featureColumns: string[];
  taskType: TaskType;
  testSize: number;
  missingNumericStrategy: "median" | "mean" | "drop";
  missingCategoricalStrategy: "most_frequent" | "constant" | "drop";
  removeDuplicates: boolean;
  scaleFeatures: boolean;
}

export async function trainModelsRequest(config: TrainConfig): Promise<TrainResponse> {
  const formData = new FormData();
  formData.append("file", config.file);
  formData.append("target_column", config.targetColumn);
  formData.append("feature_columns", JSON.stringify(config.featureColumns));
  formData.append("task_type", config.taskType);
  formData.append("test_size", String(config.testSize));
  formData.append("missing_numeric_strategy", config.missingNumericStrategy);
  formData.append("missing_categorical_strategy", config.missingCategoricalStrategy);
  formData.append("remove_duplicates", String(config.removeDuplicates));
  formData.append("scale_features", String(config.scaleFeatures));

  const res = await fetch("/api/train", {
    method: "POST",
    body: formData,
  });
  return handleApiResponse<TrainResponse>(res);
}

export async function predictTestDatasetRequest(
  testFile: File,
  modelBlob: Blob
): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append("test_file", testFile);
  formData.append("model_file", modelBlob, "best_model.joblib");

  const res = await fetch("/api/predict", {
    method: "POST",
    body: formData,
  });
  return handleApiResponse<PredictResponse>(res);
}
