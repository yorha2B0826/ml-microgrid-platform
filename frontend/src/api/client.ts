import axios from "axios";

export const apiClient = axios.create({
  baseURL: "/api/v1",
  timeout: 15000,
});

export interface RegimeOverview {
  metrics: Record<string, number>;
  timeline: { date: string; open: number; high: number; low: number; close: number; volume: number; regime_id: number; regime_label: string; position_cap: number }[];
  scatter_2d: { date: string; x: number; y: number; regime_id: number; regime_label: string }[];
  elbow_curve: { k: number; sse: number; silhouette: number }[];
}

export interface FactorAnalysis {
  model: string;
  meta_model: string;
  horizon: number;
  summary: Record<string, number | null>;
  ic_series: { date: string; ic: number | null; rank_ic: number | null }[];
  quantile_nav: { dates: string[] } & Record<"q1" | "q2" | "q3" | "q4" | "q5" | "long_short", number[]>;
  feature_importance: { factor: string; importance: number }[];
  permutation_importance: { factor: string; mean_drop: number; std_drop: number }[];
  calibration_curve: { prob_pred: number; prob_true: number; count: number }[];
}

export interface StockDiagnosis {
  symbol: string;
  name: string;
  trade_date: string;
  regime: { regime_id: number; regime_label: string; pca_x: number; pca_y: number };
  alpha: { score: number; rank_pct: number; selected: boolean };
  meta: { win_prob: number; passed_filter: boolean };
  rl_decision: { state_label: string; policy: string; target_gross_position: number; suggested_stock_weight: number; q_values: number[] };
  shap_waterfall: { base_value: number; features: { name: string; value: number; shap_value: number }[] };
}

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

export interface BacktestHistoryItem {
  run_id: number;
  created_at: string;
  elapsed_ms: number;
  params: BacktestParams;
  metrics: Record<string, number>;
  has_snapshot?: boolean;
  mode?: "mock" | "live" | null;
}

export interface BacktestResult extends Pick<BacktestHistoryItem, "run_id" | "elapsed_ms" | "metrics"> {
  created_at?: string;
  params?: BacktestParams;
  mode?: "mock" | "live";
  rl_policy?: BacktestParams["rl_policy"];
  curves: {
    dates: string[];
    strategy_nav: number[];
    benchmark_nav: number[];
    excess_nav: number[];
    drawdown: number[];
    position_ratio: number[];
  };
  q_table_heatmap: { state_label: string; regime_id: number; signal_bin: number; dd_bin: number; best_action: number; q_values: number[] }[];
  episode_rewards: { episode: number; reward: number }[];
}
