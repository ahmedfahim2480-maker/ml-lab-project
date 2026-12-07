import React from "react";
import type { ModelMetrics, ModelResult } from "../types/ml";

interface BarChartProps {
  results: ModelResult[];
  primaryMetric: keyof ModelMetrics;
  metricLabel: string;
}

export const BarChart: React.FC<BarChartProps> = ({
  results,
  primaryMetric,
  metricLabel,
}) => {
  const validResults = results.filter(
    (r) => r.status === "Trained" && typeof r.metrics[primaryMetric] === "number"
  );

  if (validResults.length === 0) {
    return (
      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm text-slate-500">
        No numeric chart data available for {metricLabel}.
      </div>
    );
  }

  const values = validResults.map((r) => r.metrics[primaryMetric] as number);
  const maxVal = Math.max(...values, 0.01);
  const minVal = Math.min(...values, 0);

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5">
      <div className="mb-4 flex items-center justify-between">
        <h4 className="text-sm font-semibold text-[#0F294A]">
          Model Comparison Chart ({metricLabel})
        </h4>
        <span className="text-xs text-slate-500">Higher is better</span>
      </div>
      <div className="space-y-3">
        {validResults.map((item) => {
          const val = item.metrics[primaryMetric] as number;
          const clamped = Math.max(0, val);
          const denom = maxVal > 0 ? maxVal : 1;
          const widthPct =
            minVal < 0 && val <= 0
              ? 4
              : Math.max(4, Math.min(100, (clamped / denom) * 100));

          return (
            <div key={item.model_name} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span
                  className={
                    item.is_best
                      ? "font-semibold text-[#0F294A]"
                      : "font-medium text-slate-700"
                  }
                >
                  {item.model_name}
                  {item.is_best && (
                    <span className="ml-2 rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-semibold text-[#0F294A]">
                      BEST
                    </span>
                  )}
                </span>
                <span className="font-mono font-semibold text-slate-800">
                  {val.toFixed(4)}
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    item.is_best ? "bg-[#0F294A]" : "bg-sky-500"
                  }`}
                  style={{ width: `${widthPct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
