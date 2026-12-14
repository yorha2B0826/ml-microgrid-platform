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
export interface Health {
  status: string
  dataset_region: string
  models_ready: Record<'profiles' | 'prediction' | 'dispatch', boolean>
}
export interface ProfilesReport {
  is_mock?: boolean
  pca: { explained_variance_ratio: number[]; total_explained_variance: number }
  kmeans: {
    selected_k: number
    sweep: { k: number; val_silhouette: number | null; test_silhouette?: number | null }[]
    val: MetricSet
    test: MetricSet
  }
  dbscan: {
    selected_eps: number
    selected_min_samples: number
    val: { silhouette: number | null; coverage: number; n_clusters: number }
    test: { silhouette: number | null; coverage: number; n_clusters: number; noise_days: number }
  }
  cluster_profiles_test: ClusterProfile[]
  scatter_test: ScatterPoint[]
}
export interface MetricSet {
  silhouette: number | null
  davies_bouldin: number | null
  calinski_harabasz: number | null
}
export interface ClusterProfile {
  cluster_id: number
  name: string
  test_days: number
  weekend_share: number
  mean_load_mw: number
  mean_renewable_mw: number
  mean_price_eur_mwh: number
  daily_price_spread_eur_mwh: number
}
export interface ScatterPoint {
  date: string
  pc1: number
  pc2: number
  kmeans_cluster: number
  dbscan_cluster: number
  is_weekend?: boolean
  mean_load_mw?: number
  mean_price_eur_mwh?: number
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
  price_regression: RegressionReport<'eur_mwh'>
  net_load_regression: RegressionReport<'mw'>
  sample_week_price_forecast: ForecastPoint[]
}
export interface RegressionReport<U extends string> {
  selected_model: string
  models: ({ model: string } & Record<
    `val_mae_${U}` | `test_mae_${U}` | `test_rmse_${U}` | 'val_r2' | 'test_r2',
    number
  >)[]
}
export interface ForecastPoint {
  timestamp: string
  actual_price: number
  predicted_price: number
}
export interface DispatchReport {
  is_mock?: boolean
  bess_specs?: {
    capacity_mwh: number
    max_power_mw: number
    one_way_efficiency: number
    round_trip_efficiency: number
    degradation_eur_mwh: number
    episode_hours: number
    n_states: number
    continuous_feature_dim?: number
    continuous_soc_grid_points?: number
    actions: string[]
  }
  recommended_algorithm: string
  recommended_gain_vs_fixed_tou_pct: number
  recommended_gain_vs_threshold_pct: number
  lp_oracle_upper_bound: { val_net_profit_eur: number; test_net_profit_eur: number }
  strategies: StrategyRow[]
  fvi_learning_curve?: { iteration: number; val_net_profit_eur: number }[]
  sample_week_trajectory: TrajectoryPoint[]
}
export interface StrategyMetrics {
  net_profit_eur: number
  oracle_capture_ratio: number
  equivalent_cycles: number
  profit_per_cycle_eur: number
}
export interface StrategyRow {
  strategy: string
  category: string
  val: StrategyMetrics
  test: StrategyMetrics
}
export interface TrajectoryPoint {
  timestamp: string
  price_eur_mwh: number
  pred_mean_24h_eur_mwh?: number
  action?: string
  action_id: number
  soc_before_mwh: number
  soc_after_mwh: number
  step_cashflow_eur?: number
  cum_profit_eur?: number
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

// UTC 偏移用于时序排序；展示时保留报告的本地时间及原始偏移。
export function sortByTime<T extends { timestamp: string }>(rows: T[]) {
  const instant = (stamp: string) => Date.parse(stamp.replace(/([+-]\d{2})(\d{2})$/, '$1:$2'))
  return [...rows].sort((a, b) => instant(a.timestamp) - instant(b.timestamp))
}

class ApiError extends Error {
  status: number
  details: unknown
  constructor(message: string, status: number, details?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.details = details
  }
}
async function request<T>(url: string, body?: object): Promise<T> {
  let response: Response
  try {
    response = await fetch(
      '/api/' + url,
      body && {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      },
    )
  } catch {
    throw new ApiError('无法连接后端，请检查服务是否启动。', 0)
  }
  let text: string
  try {
    text = await response.text()
  } catch {
    throw new ApiError('读取后端响应失败，请重试。', response.status)
  }
  let result: unknown
  try {
    result = text ? JSON.parse(text) : undefined
  } catch {
    throw new ApiError(`后端返回了无法解析的响应（HTTP ${response.status}）。`, response.status)
  }
  if (!response.ok) {
    const detail =
      result && typeof result === 'object' && 'detail' in result
        ? (result as { detail: unknown }).detail
        : undefined
    const message = Array.isArray(detail)
      ? detail
          .map((item) =>
            typeof item === 'object' && item && 'msg' in item
              ? `${'loc' in item && Array.isArray(item.loc) ? item.loc.slice(1).join('.') + ': ' : ''}${String(item.msg)}`
              : String(item),
          )
          .join('；')
      : typeof detail === 'string'
        ? detail
        : `请求失败（HTTP ${response.status}）。`
    throw new ApiError(message, response.status, detail)
  }
  if (!result || typeof result !== 'object' || Array.isArray(result))
    throw new ApiError('后端未返回预期的 JSON 对象。', response.status)
  return result as T
}
export const api = {
  health: () => request<Health>('health'),
  dataset: () => request<Dataset>('dataset'),
  profiles: () => request<ProfilesReport>('profiles'),
  prediction: () => request<PredictionReport>('prediction'),
  dispatch: () => request<DispatchReport>('dispatch'),
  simulateDispatch: (payload: DispatchSimPayload) =>
    request<DispatchSimResult>('dispatch/simulate', payload),
}
export function num(value: number | null | undefined, digits = 2) {
  return value == null || !Number.isFinite(value)
    ? '—'
    : value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}
export const pct = (value: number | null | undefined) =>
  value == null ? '—' : num(value * 100, 1) + '%'
export const colors = ['#239bd2', '#235685', '#148b99', '#7664a3', '#516d83', '#a16044']
