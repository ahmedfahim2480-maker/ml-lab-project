export type TaskType = "classification" | "regression";

export interface ColumnInfo {
  name: string;
  dtype: string;
  inferred_type: "numeric" | "categorical";
  missing_count: number;
  unique_count: number;
  suggested_task: TaskType;
  task_reason: string;
}

export interface DatasetOverview {
  filename: string;
  total_rows: number;
  total_columns: number;
  columns: ColumnInfo[];
  column_names: string[];
  preview: Record<string, string | number | boolean | null>[];
  missing_values: Record<string, number>;
  total_missing: number;
  duplicate_rows: number;
}

export interface PreprocessingSummary {
  total_original_rows: number;
  duplicates_removed: number;
  missing_values_handled: number;
  target_missing_dropped: number;
  feature_rows_dropped: number;
  final_dataset_size: number;
  train_rows: number;
  test_rows: number;
  test_size_ratio: number;
  stratified_split: boolean;
  numeric_features: string[];
  categorical_features: string[];
  scaling_applied: boolean;
}

export interface ModelMetrics {
  accuracy?: number | null;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  roc_auc?: number | null;
  mae?: number | null;
  mse?: number | null;
  rmse?: number | null;
  r2_score?: number | null;
}

export interface ModelResult {
  model_name: string;
  model_type: string;
  status: "Trained" | "Failed";
  error: string | null;
  metrics: ModelMetrics;
  is_best?: boolean;
}

export interface BestModelInfo {
  model_name: string;
  model_type: string;
  score: number | null;
  metric_label: string;
  status: string;
  filename: string;
  model_size_bytes: number;
}

export interface TrainResponse {
  task_type: TaskType;
  preprocessing_summary: PreprocessingSummary;
  primary_metric: string;
  primary_metric_label: string;
  selection_explanation: string;
  results: ModelResult[];
  best_model: BestModelInfo;
  model_base64: string;
}

export interface PredictResponse {
  total_rows: number;
  columns: string[];
  preview: Record<string, string | number | boolean | null>[];
  csv_content: string;
  model_name: string;
  task_type: TaskType;
  has_actual_target: boolean;
  evaluation_metrics: ModelMetrics | null;
}
