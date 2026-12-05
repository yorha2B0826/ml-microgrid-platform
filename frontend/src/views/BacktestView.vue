<script setup lang="ts">
import { computed, onMounted, reactive, ref } from "vue";
import { apiClient, type BacktestHistoryItem, type BacktestParams, type BacktestResult } from "@/api/client";
import BacktestChart from "@/components/BacktestChart.vue";
import ResearchChart from "@/components/ResearchChart.vue";

const form = reactive<BacktestParams>({
  alpha_model: "lightgbm", regime_model: "kmeans", meta_model: "rf", rl_policy: "q_learning",
  top_pct: 0.1, prob_threshold: 0.5, cost_bps: 15, drawdown_penalty: 2,
  enable_meta_labeling: true, panic_position_cap: 0.4,
});
const policies = {
  q_learning: "Q-Learning", sarsa: "SARSA", rule: "聚类规则", full_invest: "满仓策略",
};
const metrics = [
  { key: "annual_return", label: "年化收益", unit: "%" },
  { key: "sharpe", label: "夏普比率", unit: "" },
  { key: "max_drawdown", label: "最大回撤", unit: "%" },
  { key: "avg_position", label: "平均仓位", unit: "%" },
];
const views = { nav: "净值", drawdown: "回撤", position: "仓位" } as const;
const view = ref<keyof typeof views>("nav");
const result = ref<BacktestResult | null>(null);
const history = ref<BacktestHistoryItem[]>([]);
const pending = ref<"run" | number | null>(null);
const loadingHistory = ref(false);
const historyError = ref(false);
const error = ref("");
const restored = ref(false);
const chartRegion = ref<HTMLElement>();
const dates = computed(() => result.value?.curves.dates ?? []);
const resultPolicy = computed(() => result.value?.rl_policy ?? result.value?.params?.rl_policy);
const showRlCharts = computed(() => resultPolicy.value === "q_learning" || resultPolicy.value === "sarsa");
const qTable = computed(() => {
  const rows = result.value?.q_table_heatmap ?? [];
  const values = rows.flatMap((row, rowIndex) => row.q_values.map((value, action) => [action, rowIndex, value]));
  const limit = Math.max(0.01, ...values.map(cell => Math.abs(cell[2])));
  return {
    grid: { left: 82, right: 16, top: 13, bottom: 55 },
    tooltip: { position: "top", confine: true, renderMode: "richText",
      formatter: ({ value }: { value: number[] }) => `${rows[value[1]].state_label}\n仓位 ${[0, 30, 70, 100][value[0]]}% · Q 值 ${value[2].toFixed(4)}` },
    xAxis: { type: "category", data: ["0%", "30%", "70%", "100%"] },
    yAxis: { type: "category", data: rows.map(row => row.state_label), axisLabel: { width: 76, overflow: "truncate" } },
    visualMap: { min: -limit, max: limit, orient: "horizontal", left: "center", bottom: 4,
      inRange: { color: ["#a95869", "#f4f7fe", "#245fe5"] } },
    series: [{ type: "heatmap", data: values }],
  };
});
const rewards = computed(() => ({
  color: ["#245fe5"], grid: { left: 12, right: 18, top: 20, bottom: 22, containLabel: true },
  xAxis: { type: "value", minInterval: 1, name: "轮", nameLocation: "start" }, yAxis: { type: "value", scale: true },
  series: [{ type: "line", name: "累计奖励", data: result.value?.episode_rewards.map(point => [point.episode, point.reward]) }],
}));
const dateFormat = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "short",
});

function formatMetric(value: number | undefined, unit = "%") {
  return value === undefined ? "—" : unit ? `${(value * 100).toFixed(2)}%` : value.toFixed(2);
}

async function refreshHistory(openLatest = false) {
  loadingHistory.value = true;
  historyError.value = false;
  try {
    const { data } = await apiClient.get<BacktestHistoryItem[]>("/backtest/history");
    history.value = data;
    const latest = data.find((item) => item.has_snapshot);
    if (openLatest && latest && pending.value === null && !result.value) {
      await restore(latest.run_id, false);
    }
  } catch {
    historyError.value = true;
  } finally {
    loadingHistory.value = false;
  }
}

async function runBacktest() {
  if (pending.value !== null) return;
  pending.value = "run";
  error.value = "";
  try {
    const params = { ...form };
    const { data } = await apiClient.post<BacktestResult>("/backtest/run", params);
    result.value = { ...data, params: data.params ?? params };
    restored.value = false;
    view.value = "nav";
    await refreshHistory();
  } catch {
    error.value = "回测未完成。请检查参数和服务连接后重试。";
  } finally {
    pending.value = null;
  }
}

async function restore(runId: number, focusChart = true) {
  if (pending.value !== null) return;
  pending.value = runId;
  error.value = "";
  try {
    const { data } = await apiClient.get<BacktestResult>(`/backtest/history/${runId}`);
    const params = data.params ?? history.value.find(item => item.run_id === runId)?.params;
    result.value = { ...data, params };
    if (params) Object.assign(form, params);
    restored.value = true;
    view.value = "nav";
    if (focusChart) chartRegion.value?.focus();
  } catch {
    error.value = `未能读取回测 #${runId}。请刷新历史后重试。`;
  } finally {
    pending.value = null;
  }
}

onMounted(() => refreshHistory(true));
</script>

<template>
  <div class="backtest">
    <header class="page-heading">
      <div><h1>策略回测</h1><p>比较策略与基准的表现，回看每次实验的原始曲线。</p></div>
      <span class="tag" :class="{ live: result?.mode === 'live' }">
        {{ result?.mode === 'live' ? '真实结果' : '模拟数据' }}
      </span>
    </header>
    <p v-if="error" class="message" role="alert">{{ error }}</p>

    <div class="lab">
      <section ref="chartRegion" class="frame performance" tabindex="-1" aria-labelledby="performance-title">
        <div class="frame-title">
          <div>
            <h2 id="performance-title">策略表现</h2>
            <p v-if="result" aria-live="polite">
              {{ resultPolicy ? policies[resultPolicy] + ' / ' : '' }}回测 #{{ result.run_id }}{{ restored ? '（历史快照）' : '' }}
            </p>
            <p v-else>运行后显示净值、回撤和仓位。</p>
          </div>
          <div v-if="result" class="switcher" role="group" aria-label="切换图表">
            <button v-for="(label, key) in views" :key="key" type="button" :aria-pressed="view === key" @click="view = key">{{ label }}</button>
          </div>
        </div>
        <div v-if="result" class="metric-strip">
          <div v-for="metric in metrics" :key="metric.key"><span>{{ metric.label }}</span><strong>{{ formatMetric(result.metrics[metric.key], metric.unit) }}</strong></div>
        </div>
        <template v-if="result && dates.length">
          <div class="chart-caption">
            <span v-if="view === 'nav'" class="legend"><span>策略净值</span><span>沪深 300 基准</span></span>
            <span v-else>{{ view === 'drawdown' ? '相对历史峰值' : '策略总仓位' }}</span>
            <span class="date-range">{{ dates[0] }} 至 {{ dates[dates.length - 1] }}</span>
          </div>
          <BacktestChart :curves="result.curves" :view="view" />
        </template>
        <div v-else class="chart-empty">
          <svg viewBox="0 0 56 42" fill="none" aria-hidden="true"><path d="M3 3v36h50M9 31l10-9 8 4L41 12l8 3" /></svg>
          <strong>{{ pending === 'run' ? '正在生成回测曲线' : '暂无回测曲线' }}</strong>
          <span>选择一种仓位策略并运行，或从历史中打开已有快照。</span>
        </div>
      </section>

      <section class="frame controls" aria-labelledby="controls-title">
        <div class="frame-title"><div><h2 id="controls-title">回测设置</h2><p>选择仓位策略和运行参数</p></div></div>
        <form @submit.prevent="runBacktest">
          <fieldset :disabled="pending !== null">
            <legend>仓位策略</legend>
            <div class="policy-grid">
              <label v-for="(label, key) in policies" :key="key" :class="{ selected: form.rl_policy === key }">
                <input v-model="form.rl_policy" type="radio" name="policy" :value="key" />{{ label }}
              </label>
            </div>
            <label class="field">交易费率 (bps)<input v-model.number="form.cost_bps" type="number" min="0" max="100" step="any" required /></label>
            <label class="field">回撤惩罚 λ<input v-model.number="form.drawdown_penalty" type="number" min="0" max="10" step="any" required /></label>
            <details>
              <summary>更多参数</summary>
              <div class="advanced">
                <label class="field">选股模型<select v-model="form.alpha_model"><option value="lightgbm">LightGBM</option><option value="gbdt">GBDT</option><option value="ridge">Ridge</option><option value="elasticnet">ElasticNet</option></select></label>
                <label class="field">市场状态模型<select v-model="form.regime_model"><option value="kmeans">K-Means</option><option value="hierarchical">层次聚类</option><option value="dbscan">DBSCAN</option><option value="gmm">GMM</option></select></label>
                <label class="field">元标签模型<select v-model="form.meta_model"><option value="rf">随机森林</option><option value="lr">逻辑回归</option><option value="svm">SVM</option></select></label>
                <label class="field">选股比例<input v-model.number="form.top_pct" type="number" min="0.02" max="0.5" step="any" required /></label>
                <label class="field">胜率阈值<input v-model.number="form.prob_threshold" type="number" min="0" max="0.95" step="any" required /></label>
                <label class="field">恐慌仓位上限<input v-model.number="form.panic_position_cap" type="number" min="0" max="1" step="any" required /></label>
                <label class="check-field"><input v-model="form.enable_meta_labeling" type="checkbox" />启用元标签</label>
              </div>
            </details>
            <button class="run" type="submit">{{ pending === 'run' ? '正在运行…' : '运行回测' }}</button>
          </fieldset>
        </form>
        <p class="hint">真实引擎尚未接入。当前只按策略切换示例曲线，其他参数会随结果保存。</p>
      </section>
    </div>

    <section v-if="result && showRlCharts && (result.q_table_heatmap.length || result.episode_rewards.length)" class="research-grid" aria-label="强化学习结果">
      <article v-if="result.q_table_heatmap.length" class="research-panel">
        <h2>Q-Table 热力图</h2><p>横轴为目标仓位，纵轴为组合状态。</p>
        <ResearchChart class="q-heatmap" :option="qTable" label="组合状态与仓位动作的 Q 值热力图" />
      </article>
      <article v-if="result.episode_rewards.length" class="research-panel">
        <h2>训练奖励</h2><p>展示每轮训练累计奖励的变化。</p>
        <ResearchChart :option="rewards" label="强化学习训练奖励曲线" />
      </article>
    </section>

    <section class="frame archive" aria-labelledby="history-title">
      <div class="frame-title">
        <div><h2 id="history-title">回测历史</h2><p>打开快照可恢复当时的参数和曲线，不会重新运行。</p></div>
        <button class="secondary" type="button" :disabled="loadingHistory || pending !== null" @click="refreshHistory()">刷新</button>
      </div>
      <p v-if="historyError" class="history-state" role="alert">暂时无法读取历史。请检查服务连接后点击刷新。</p>
      <p v-if="!history.length && !historyError" class="history-state">{{ loadingHistory ? '正在读取历史…' : '还没有记录。运行一次回测后，结果会自动保存在这里。' }}</p>
      <div v-if="history.length" class="table-scroll" tabindex="0" role="region" aria-label="回测历史记录表">
        <table>
          <thead><tr><th scope="col">编号 / 时间</th><th scope="col">策略</th><th scope="col">曲线快照</th><th scope="col">年化收益</th><th scope="col">最大回撤</th><th scope="col">来源</th></tr></thead>
          <tbody>
            <tr v-for="item in history" :key="item.run_id" :class="{ current: result?.run_id === item.run_id }">
              <td><strong>#{{ item.run_id }}</strong><time :datetime="item.created_at">{{ dateFormat.format(new Date(item.created_at)) }}</time></td>
              <td>{{ policies[item.params.rl_policy] }}</td>
              <td><button v-if="item.has_snapshot" class="text-button" type="button" :aria-label="`打开快照 #${item.run_id}`" :disabled="pending !== null" @click="restore(item.run_id)">{{ pending === item.run_id ? '读取中…' : '打开快照' }}</button><span v-else class="muted">未保存曲线</span></td>
              <td>{{ formatMetric(item.metrics.annual_return) }}</td>
              <td>{{ formatMetric(item.metrics.max_drawdown) }}</td>
              <td>{{ item.mode === 'mock' ? '模拟' : item.mode === 'live' ? '真实' : '旧记录' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.backtest { font-variant-numeric: tabular-nums; }
.page-heading { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 21px; }
h1, h2, p { margin: 0; }
h1 { font-size: clamp(25px, 3vw, 34px); font-weight: 760; line-height: 1.25; }
.page-heading p { margin-top: 7px; color: var(--secondary); font-size: 14px; }
.tag { white-space: nowrap; border: 1px solid #cbdcff; color: #184cbd; background: var(--blue-soft); padding: 4px 10px; border-radius: 5px; font-size: 12px; }
.tag.live { border-color: #b6d2db; color: #20546a; background: #e9f5f7; }
.lab { display: grid; grid-template-columns: minmax(0, 1fr) 290px; align-items: start; gap: 18px; }
.frame { min-width: 0; border: 1px solid var(--border); border-radius: 11px; background: var(--paper); }
.performance { border-top: 3px solid var(--blue); }
.frame-title { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; padding: 17px 20px 14px; }
h2 { font-size: 17px; font-weight: 700; }
.frame-title p, .hint { margin-top: 3px; color: var(--secondary); font-size: 12px; }
.metric-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 0 20px; padding: 11px 0; border-block: 1px solid var(--border); }
.metric-strip div { padding: 1px 12px; border-right: 1px solid var(--border); }
.metric-strip div:first-child { padding-left: 0; }
.metric-strip div:last-child { border: 0; }
.metric-strip span { color: var(--secondary); font-size: 12px; display: block; }
.metric-strip strong { display: block; font-size: clamp(17px, 2.1vw, 25px); line-height: 1.45; white-space: nowrap; }
.metric-strip div:first-child strong { color: #184cbd; }
.switcher { display: flex; border: 1px solid var(--border); border-radius: 7px; padding: 2px; background: var(--canvas); flex: none; }
.switcher button { color: var(--secondary); border: 0; border-radius: 4px; padding: 4px 8px; background: transparent; cursor: pointer; font-size: 12px; }
.switcher button[aria-pressed="true"] { background: var(--paper); color: #184cbd; box-shadow: 0 0 0 1px var(--border); font-weight: 700; }
.chart-caption { min-height: 37px; padding: 11px 21px 0; display: flex; justify-content: space-between; gap: 6px 16px; flex-wrap: wrap; color: var(--secondary); font-size: 11px; }
.legend { display: flex; gap: 14px; }
.legend span::before { content: ""; display: inline-block; width: 15px; border-top: 2px solid var(--blue); margin: 0 6px 3px 0; }
.legend span + span::before { border-top: 2px dashed #7688a8; }
.chart-empty { padding: 45px 18px; min-height: 370px; color: var(--secondary); display: grid; place-content: center; justify-items: center; gap: 8px; text-align: center; font-size: 13px; border-top: 1px solid var(--border); }
.chart-empty strong { color: var(--ink); font-size: 16px; }
.chart-empty svg { width: 57px; stroke: var(--blue); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; margin-bottom: 4px; }
.controls form { padding: 0 20px; }
fieldset { padding: 0; margin: 0; border: 0; min-width: 0; }
legend, .field, .check-field, summary { font-size: 13px; font-weight: 650; }
legend { padding: 0; margin-bottom: 7px; }
.policy-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
.policy-grid label { display: flex; align-items: center; gap: 5px; min-height: 34px; padding: 5px 7px; border: 1px solid var(--border); border-radius: 6px; font-size: 12px; cursor: pointer; }
.policy-grid label.selected { border-color: #9bbaff; background: var(--blue-soft); color: #184cbd; }
.policy-grid input, .check-field input { accent-color: var(--blue); margin: 0 2px 0 0; }
.field { display: grid; gap: 5px; margin-top: 12px; }
.field input, .field select { min-width: 0; width: 100%; color: var(--ink); border: 1px solid var(--border); border-radius: 6px; background: white; padding: 6px 9px; }
.check-field { display: flex; align-items: center; gap: 4px; margin-top: 10px; }
details { margin-top: 13px; }
summary { color: #184cbd; cursor: pointer; width: fit-content; }
.advanced { padding-bottom: 3px; }
button { cursor: pointer; }
button:disabled { cursor: not-allowed; opacity: .65; }
.run { margin-top: 15px; min-height: 38px; width: 100%; border: 0; border-radius: 6px; background: var(--blue); color: white; font-weight: 700; }
.run:hover:not(:disabled) { background: #1b4fc6; }
.hint { padding: 0 20px 17px; margin-top: 12px; line-height: 1.6; }
.archive { margin-top: 18px; }
.secondary { border: 1px solid var(--border); background: white; color: #184cbd; border-radius: 6px; padding: 4px 10px; font-size: 13px; flex: none; }
.table-scroll { overflow-x: auto; border-radius: 0 0 11px 11px; }
table { width: 100%; border-collapse: collapse; white-space: nowrap; font-size: 13px; }
th, td { text-align: left; padding: 10px 15px; }
th:first-child, td:first-child { padding-left: 20px; }
th { color: var(--secondary); background: #f6f9ff; font-size: 12px; font-weight: 650; border-top: 1px solid var(--border); }
td { border-top: 1px solid var(--border); }
td time { margin-left: 8px; color: var(--secondary); font-size: 11px; }
tr.current { background: #f3f7ff; }
.text-button { background: transparent; border: 0; color: #184cbd; padding: 2px 0; font-weight: 650; }
.text-button:hover { text-decoration: underline; }
.muted { color: var(--secondary); }
.history-state, .message { color: var(--secondary); font-size: 13px; padding: 12px 20px; border-top: 1px solid var(--border); }
.q-heatmap { height: 380px; }
.message { margin-bottom: 12px; border: 1px solid #dccca7; color: #6b4710; background: #fff9e8; border-radius: 6px; }
@media (max-width: 1100px) { .lab { grid-template-columns: minmax(0, 1fr) 248px; gap: 12px; } }
@media (min-width: 761px) and (max-width: 850px), (max-width: 680px) {
  .lab { grid-template-columns: minmax(0, 1fr); }
  .controls { grid-row: 1; }
  .chart-empty { min-height: 260px; }
}
@media (max-width: 450px) {
  .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 8px; }
  .metric-strip div:nth-child(even) { border-right: 0; }
  .metric-strip div:nth-child(odd) { padding-left: 0; }
  td time { display: block; margin-left: 0; }
  th, td { padding-inline: 10px; }
}
</style>
