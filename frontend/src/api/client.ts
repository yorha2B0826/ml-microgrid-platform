export interface SplitInfo {
  start: string
  end: string
  hours: number
  negative_price_hours: number
  mean_price_eur_mwh: number
  mean_load_mw: number
  renewable_share: number
}

export interface Dataset {
  source_url: string
  region: string
  license: string
  sha256: string
  total_hours: number
  start_local: string
  end_local: string
  negative_price_hours: number
  price_range_eur_mwh: [number, number]
  splits: Record<string, SplitInfo>
}

export interface ProfilesReport {
  is_mock?: boolean
  pca: { explained_variance_ratio: number[]; total_explained_variance: number }
  kmeans: {
    selected_k: number
    val: { silhouette: number; davies_bouldin: number; calinski_harabasz: number }
    test: { silhouette: number; davies_bouldin: number; calinski_harabasz: number }
  }
  dbscan: {
    selected_eps: number
    selected_min_samples: number
    val: { silhouette: number; coverage: number; n_clusters: number }
    test: { silhouette: number; coverage: number; n_clusters: number; noise_days: number }
  }
  cluster_profiles_test: {
    cluster_id: number
    name: string
    test_days: number
    weekend_share: number
    mean_load_mw: number
    mean_renewable_mw: number
    mean_price_eur_mwh: number
    daily_price_spread_eur_mwh: number
  }[]
}

export interface PredictionReport {
  is_mock?: boolean
  high_price_classification: {
    selected_model: string
    selected_threshold: number
    models: {
      model: string
      val_auc: number
      val_ap: number
      val_f1: number
      test_auc: number
      test_ap: number
      test_f1: number
      test_brier: number
    }[]
  }
  price_regression: {
    selected_model: string
    models: {
      model: string
      val_mae_eur_mwh: number
      val_r2: number
      test_mae_eur_mwh: number
      test_rmse_eur_mwh: number
      test_r2: number
    }[]
  }
  net_load_regression: {
    selected_model: string
    models: {
      model: string
      val_mae_mw: number
      val_r2: number
      test_mae_mw: number
      test_rmse_mw: number
      test_r2: number
    }[]
  }
}

export interface DispatchReport {
  is_mock?: boolean
  recommended_algorithm: string
  recommended_gain_vs_fixed_tou_pct: number
  recommended_gain_vs_threshold_pct: number
  lp_oracle_upper_bound: { val_net_profit_eur: number; test_net_profit_eur: number }
  strategies: {
    strategy: string
    category: string
    val: { net_profit_eur: number; oracle_capture_ratio: number; equivalent_cycles: number; profit_per_cycle_eur: number }
    test: { net_profit_eur: number; oracle_capture_ratio: number; equivalent_cycles: number; profit_per_cycle_eur: number }
  }[]
}

export interface DispatchSimPayload {
  soc_mwh: number
  hour: number
  price_now_eur_mwh: number
  roll_mean_24h_eur_mwh: number
  pred_mean_6h_eur_mwh: number
  pred_mean_24h_eur_mwh: number
  algorithm?: string | null
}

export interface DispatchSimResult {
  is_mock: boolean
  algorithm: string
  state_id: number
  action_id: number
  action_name: string
  power_mw: number
}

async function request<T>(url: string, body?: object): Promise<T> {
  const response = await fetch('/api/' + url, body && {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const result = await response.json()
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '请求参数无效')
  return result
}

export const api = {
  dataset: () => request<Dataset>('dataset'),
  profiles: () => request<ProfilesReport>('profiles'),
  prediction: () => request<PredictionReport>('prediction'),
  dispatch: () => request<DispatchReport>('dispatch'),
  simulateDispatch: (payload: DispatchSimPayload) => request<DispatchSimResult>('dispatch/simulate', payload),
}

export function num(value: number | null | undefined, digits = 2) {
  return value == null
    ? '—'
    : value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}
export const pct = (value: number) => num(value * 100, 1) + '%'
export const colors = ['#13866b', '#bf7832', '#7765ae', '#4476a9', '#bb5573', '#6e9048']
