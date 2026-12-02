import axios from "axios";

export const apiClient = axios.create({
  baseURL: "/api/v1",
  timeout: 15000,
});

export interface BacktestParams {
  alpha_model: "lightgbm" | "ridge" | "elasticnet";
  regime_model: "gmm" | "kmeans" | "hierarchical";
  meta_model: "rf" | "lr" | "svm";
  top_pct: number;
  take_profit_k: number;
  stop_loss_k: number;
  max_holding_days: number;
  prob_threshold: number;
  cost_bps: number;
  enable_regime_control: boolean;
  enable_meta_labeling: boolean;
  panic_position_cap: number;
}
