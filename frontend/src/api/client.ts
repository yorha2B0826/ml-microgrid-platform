export type Point = [number, number]
export interface Classification { auc: number; ap: number; f1: number; recall: number; precision: number; matrix: number[][] }
export interface Regression { mae: number; r2: number }
export interface Metrics { classification: Classification; energy: Regression; duration: Regression }
export interface Dataset {
  raw: number; source: string; generated_at: string
  splits: Record<string, { start: string; end_exclusive: string; sessions: number; fast: number; declared: number }>
}
export interface Profiles {
  kmeans: ClusterMetrics & { k: number }; dbscan: ClusterMetrics & { eps: number; min_samples: number }
  pca_variance: number; points: [number, number, number, number][]
  means: { label: number; count: number; arrival: number; dwell: number; energy: number }[]
  k_trials: (ClusterMetrics & { k: number })[]
  db_trials: (ClusterMetrics & { eps: number; min_samples: number })[]
}
interface ClusterMetrics { silhouette: number | null; coverage: number; clusters: number; noise: number }
export interface Prediction {
  selected: string; threshold: number; positive_rate: number
  validation: Record<string, Metrics>; test: Record<string, Metrics>
  groups: Record<string, Metrics & { sessions: number }>
  folds: { month: string; validation: number; metrics: Record<string, Metrics> | null }[]
  roc: Point[]; pr: Point[]
  course_models: { name: string; validation: Classification; test: Classification }[]
}
export interface Arrival {
  arrival: string; device: 'AC' | 'DC'; declared_hours: number | null; declared_kwh: number | null
}
export interface ArrivalResult { predicted_hours: number; predicted_kwh: number; short_score: number; threshold: number; short_stay: boolean }
export interface Totals {
  energy: number; shortfall: number; target: number; sessions: number; cost: number; peak: number
  completion_energy: number; completion_rate: number; reward: number; mean_episode_peak: number
}
export interface Dispatch {
  recommended: string; site_kw: number; port_kw: number; fast_kw: number; oracle_kwh: number; step_hours: number
  counts: Record<string, { episodes: number; sessions: number }>
  strategies: Record<string, { total: Totals; episodes: (Totals & { start: string; end: string })[] }>
  td: Record<string, { traces: { episodes: number; reward: number }[][]; selected_episode: number }>
}
export interface Replay {
  start: string; end_exclusive: string
  strategies: Record<string, { metrics: Totals; series: [number, number, number, number][] }>
}

async function get<T>(url: string, body?: object): Promise<T> {
  const response = await fetch('/api/' + url, body && {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  const result = await response.json()
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '请求参数无效')
  return result
}

export const api = {
  dataset: () => get<Dataset>('dataset'),
  profiles: () => get<Profiles>('profiles/report'),
  prediction: () => get<Prediction>('prediction/report'),
  dispatch: () => get<Dispatch>('dispatch/report'),
  predict: (arrival: Arrival) => get<ArrivalResult>('prediction/session', arrival),
  replay: (window: string, strategy: string) => get<Replay>(
    'dispatch/replay/' + encodeURIComponent(window) + '?strategy=' + encodeURIComponent(strategy),
  ),
}

export function num(value: number | null | undefined, digits = 2) {
  return value == null ? '—' : value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}
export const pct = (value: number) => num(value * 100, 1) + '%'
export const colors = ['#13866b', '#bf7832', '#7765ae', '#4476a9', '#bb5573', '#6e9048']
