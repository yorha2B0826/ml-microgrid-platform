import axios from "axios";

export const apiClient = axios.create({
  baseURL: "/api/v1",
  timeout: 15000,
});

export interface BacktestParams {
  alpha_model: "lightgbm" | "gbdt" | "ridge" | "elasticnet";
  regime_model: "kmeans" | "hierarchical" | "dbscan" | "gmm";
  meta_model: "rf" | "lr" | "svm";
  rl_policy: "q_learning" | "sarsa" | "rule" | "full_invest";
  top_pct: number;
  prob_threshold: number;
  cost_bps: number;
  drawdown_penalty: number;
  enable_meta_labeling: boolean;
  panic_position_cap: number;
}
