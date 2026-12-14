<script setup lang="ts">
import { computed, reactive, ref } from 'vue'
import {
  api,
  num,
  pct,
  sortByTime,
  type DispatchSimPayload,
  type DispatchSimResult,
  type StrategyRow,
} from '../api/client'
import { useResearch } from '../api/useResearch'
import ResearchChart from '../components/ResearchChart.vue'
import LoadState from '../components/LoadState.vue'
import SourceBadge from '../components/SourceBadge.vue'

const { data, error, loading, reload } = useResearch(api.dispatch)

const sampleNeg = {
  soc_mwh: 0.5,
  hour: 3,
  price_now_eur_mwh: -10,
  roll_mean_24h_eur_mwh: 25,
  pred_mean_6h_eur_mwh: 22,
  pred_mean_24h_eur_mwh: 28,
}
const samplePeak = {
  soc_mwh: 1.5,
  hour: 19,
  price_now_eur_mwh: 75,
  roll_mean_24h_eur_mwh: 30,
  pred_mean_6h_eur_mwh: 32,
  pred_mean_24h_eur_mwh: 30,
}

const form = reactive<DispatchSimPayload>({ ...sampleNeg })
const selectedAlgo = ref('')

const fields = [
  { key: 'soc_mwh', label: '电池余量 (MWh)', min: 0, max: 2, step: 'any' },
  { key: 'hour', label: '当地小时 (0–23)', min: 0, max: 23, step: '1' },
  { key: 'price_now_eur_mwh', label: '当前电价 (EUR/MWh)', step: 'any' },
  { key: 'roll_mean_24h_eur_mwh', label: '过去 24h 均价 (EUR/MWh)', step: 'any' },
  { key: 'pred_mean_6h_eur_mwh', label: '未来 6h 预测均价 (EUR/MWh)', step: 'any' },
  { key: 'pred_mean_24h_eur_mwh', label: '未来 24h 预测均价 (EUR/MWh)', step: 'any' },
] as const

const CONTINUOUS_NAMES = new Set(['拟合值迭代 (FVI)', 'Dual-DP 价值近似'])
const isContinuousAlgo = (name?: string | null) => Boolean(name && CONTINUOUS_NAMES.has(name))
const strategyKind = (row: StrategyRow) => {
  if (row.category === 'baseline') return '规则基线'
  return isContinuousAlgo(row.strategy) ? '连续状态 RL' : '表格 RL'
}

const rlAlgorithms = computed(
  () => data.value?.strategies.filter((row) => row.category === 'rl').map((row) => row.strategy) ?? [],
)

const simResult = ref<DispatchSimResult>()
const simError = ref('')
const simLoading = ref(false)
const submitted = ref('')
const currentPayloadKey = () => JSON.stringify({ ...form, algorithm: selectedAlgo.value || null })
const stale = computed(() => Boolean(simResult.value) && submitted.value !== currentPayloadKey())
const simRealBadge = computed(() =>
  isContinuousAlgo(simResult.value?.algorithm) ? '连续价值策略' : '真实策略表',
)

const selectedPeriod = ref<'val' | 'test'>('test')
const oracle = computed(
  () => data.value?.lp_oracle_upper_bound[`${selectedPeriod.value}_net_profit_eur`],
)
const recommendedRow = computed(() =>
  data.value?.strategies.find((row) => row.strategy === data.value?.recommended_algorithm),
)

const barColor = (row: StrategyRow) => {
  if (row.category === 'baseline') return '#9bb7c9'
  if (row.strategy === data.value?.recommended_algorithm) return '#096da1'
  return isContinuousAlgo(row.strategy) ? '#148b99' : '#3da2d4'
}

const gains = computed(() => ({
  grid: { top: 40, bottom: 24, left: 16, right: 34, containLabel: true },
  tooltip: {
    trigger: 'axis',
    axisPointer: { type: 'shadow' },
    formatter: (items: { dataIndex: number }[]) => {
      const row = data.value?.strategies[items[0]?.dataIndex ?? -1]
      if (!row) return ''
      const m = row[selectedPeriod.value]
      return `${row.strategy}（${strategyKind(row)}）<br/>净收益：${num(m.net_profit_eur, 1)} EUR<br/>Oracle 捕获率：${pct(m.oracle_capture_ratio)}<br/>等效循环：${num(m.equivalent_cycles, 1)} 次`
    },
  },
  yAxis: {
    type: 'category',
    inverse: true,
    data: data.value?.strategies.map((row) => row.strategy) ?? [],
    axisLabel: { width: 122, overflow: 'truncate' },
  },
  // markLine 不参与自动缩放，显式纳入 Oracle，避免上限超出图外。
  xAxis: {
    type: 'value',
    name: 'EUR',
    nameLocation: 'middle',
    nameGap: 23,
    max: ({ max }: { max: number }) => Math.max(max, (oracle.value ?? max) * 1.09, 0),
    min: ({ min }: { min: number }) => Math.min(min, (oracle.value ?? min) * 1.09, 0),
    axisLabel: { formatter: (value: number) => num(value, 0) },
  },
  series: [
    {
      name: '策略净收益',
      type: 'bar',
      barMaxWidth: 24,
      itemStyle: { borderRadius: [0, 5, 5, 0] },
      data:
        data.value?.strategies.map((row) => ({
          value: row[selectedPeriod.value].net_profit_eur,
          itemStyle: { color: barColor(row) },
        })) ?? [],
      markLine: {
        symbol: 'none',
        label: { formatter: 'LP Oracle', position: 'insideStartTop' },
        lineStyle: { color: '#875300', width: 2, type: 'dashed' },
        data: [{ xAxis: oracle.value }],
      },
    },
  ],
}))

const rows = computed(() => sortByTime(data.value?.sample_week_trajectory || []))
const timeIndex = ref(0)
const timeRow = computed(() => rows.value[timeIndex.value])
const actionNames = ['充电', '静置', '放电']
// 由动作 ID 映射的是策略指令功率，不是电池实际吞吐功率。
const commandMw = [0.5, 0, -0.5]
const timestamps = computed(() => rows.value.map((point) => point.timestamp))
const tooltipRow = (index: number) => {
  const row = rows.value[index]
  if (!row) return ''
  const cash =
    row.step_cashflow_eur != null && row.cum_profit_eur != null
      ? `\n当步现金流 ${num(row.step_cashflow_eur)} EUR · 累计净收益 ${num(row.cum_profit_eur)} EUR`
      : ''
  return `${row.timestamp}\n电价 ${num(row.price_eur_mwh)} EUR/MWh\n${actionNames[row.action_id]} ${num(commandMw[row.action_id], 1)} MW\n储能 ${num(row.soc_before_mwh, 3)} → ${num(row.soc_after_mwh, 3)} MWh${cash}`
}
const trajectory = computed(() => ({
  grid: [28, 153, 278].map((top) => ({ top, height: 77, left: 68, right: 25 })),
  axisPointer: { link: [{ xAxisIndex: 'all' }], label: { show: false } },
  tooltip: {
    trigger: 'axis',
    confine: true,
    renderMode: 'richText',
    axisPointer: { type: 'line' },
    formatter: (items: { dataIndex: number }[]) => tooltipRow(items[0]?.dataIndex),
  },
  xAxis: [0, 1, 2].map((i) => ({
    gridIndex: i,
    type: 'category',
    data: timestamps.value,
    axisLabel: { show: i === 2, formatter: (text: string) => text.slice(5, 16).replace('T', ' ') },
    axisTick: { show: i === 2 },
  })),
  yAxis: ['EUR/MWh', 'MWh', 'MW'].map((name, gridIndex) => ({
    gridIndex,
    name,
    type: 'value',
    splitNumber: 2,
    nameGap: 10,
  })),
  dataZoom: [
    { type: 'inside', xAxisIndex: [0, 1, 2] },
    { type: 'slider', xAxisIndex: [0, 1, 2], bottom: 10 },
  ],
  series: [
    {
      name: '电价',
      type: 'line',
      showSymbol: rows.value.length < 20,
      data: rows.value.map((row) => row.price_eur_mwh),
    },
    {
      name: '动作前 SOC',
      type: 'line',
      lineStyle: { type: 'dashed' },
      xAxisIndex: 1,
      yAxisIndex: 1,
      showSymbol: rows.value.length < 20,
      data: rows.value.map((row) => row.soc_before_mwh),
    },
    {
      name: '动作后 SOC',
      type: 'line',
      xAxisIndex: 1,
      yAxisIndex: 1,
      showSymbol: rows.value.length < 20,
      data: rows.value.map((row) => row.soc_after_mwh),
    },
    {
      name: '策略指令',
      type: 'bar',
      xAxisIndex: 2,
      yAxisIndex: 2,
      data: rows.value.map((row) => commandMw[row.action_id]),
    },
  ],
}))

function applyPreset(preset: typeof sampleNeg) {
  Object.assign(form, preset)
  simError.value = ''
}

async function submit() {
  if (simLoading.value) return
  const request: DispatchSimPayload = {
    ...form,
    ...(selectedAlgo.value ? { algorithm: selectedAlgo.value } : {}),
  }
  if (
    !fields.every(({ key }) => Number.isFinite(request[key])) ||
    !Number.isInteger(request.hour) ||
    request.hour < 0 ||
    request.hour > 23 ||
    request.soc_mwh < 0 ||
    request.soc_mwh > 2
  ) {
    simError.value = '请输入有限数值：电池余量 0–2 MWh，小时为 0–23 的整数。'
    return
  }
  simLoading.value = true
  simError.value = ''
  try {
    simResult.value = await api.simulateDispatch(request)
    submitted.value = currentPayloadKey()
  } catch (cause) {
    simError.value = cause instanceof Error ? cause.message : '仿真请求失败'
  } finally {
    simLoading.value = false
  }
}
</script>
<template>
  <section class="page-title">
    <h1>储能调度</h1>
  </section>
  <div class="grid dispatch-grid">
    <section class="panel">
      <h2>策略净收益与理论上限</h2>
      <p>对比规则基线、450 状态表格 RL 与连续状态价值逼近 RL；LP Oracle 为事后全知上限，不可执行。</p>
      <LoadState :error="error" :loading="loading && !data" @retry="reload" />
      <template v-if="data"
        ><div class="toolbar">
          <SourceBadge :mock="data.is_mock" real="真实回测" example="示例回测" />
          <div class="segmented">
            <button
              type="button"
              :aria-pressed="selectedPeriod === 'val'"
              @click="selectedPeriod = 'val'"
            >
              验证集</button
            ><button
              type="button"
              :aria-pressed="selectedPeriod === 'test'"
              @click="selectedPeriod = 'test'"
            >
              测试集
            </button>
          </div>
        </div>
        <ResearchChart
          v-if="data.strategies.length"
          class="gains-chart"
          :option="gains"
          label="策略净收益和对应时期 LP Oracle 上限"
        />
        <p v-else class="empty">暂无策略记录。</p>
        <p class="dispatch-summary">
          本期 Oracle：{{ num(oracle, 1) }} EUR · 报告推荐：<b>{{ data.recommended_algorithm }}</b>
          <template v-if="recommendedRow">
            （上限捕获 {{ pct(recommendedRow[selectedPeriod].oracle_capture_ratio) }}）
          </template>
          <template v-if="selectedPeriod === 'test'">
            · 较定时充放 +{{ num(data.recommended_gain_vs_fixed_tou_pct, 1) }}% · 较阈值规则 +{{
              num(data.recommended_gain_vs_threshold_pct, 1)
            }}%
          </template>
        </p>
        <div v-if="data.strategies.length" class="scroll">
          <table>
            <thead>
              <tr>
                <th>策略</th>
                <th>类型</th>
                <th>净收益 EUR</th>
                <th>上限捕获</th>
                <th>等效循环</th>
                <th>单循环收益 EUR</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="row in data.strategies"
                :key="row.strategy"
                :class="{ highlight: row.strategy === data.recommended_algorithm }"
              >
                <th scope="row">{{ row.strategy }}</th>
                <td>{{ strategyKind(row) }}</td>
                <td>{{ num(row[selectedPeriod].net_profit_eur, 1) }}</td>
                <td>{{ pct(row[selectedPeriod].oracle_capture_ratio) }}</td>
                <td>{{ num(row[selectedPeriod].equivalent_cycles, 1) }}</td>
                <td>{{ num(row[selectedPeriod].profit_per_cycle_eur, 2) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>
    </section>
    <section class="panel sim-card">
      <h2>单小时仿真</h2>
      <p>支持在连续状态价值策略与表格型 RL 之间切换，验证不同电价与余量下的实时充放电决策。</p>
      <form @submit.prevent="submit">
        <label v-if="rlAlgorithms.length" class="algo-select"
          >决策算法
          <select v-model="selectedAlgo" :disabled="simLoading">
            <option value="">默认推荐（{{ data?.recommended_algorithm }}）</option>
            <option v-for="algo in rlAlgorithms" :key="algo" :value="algo">{{ algo }}</option>
          </select>
        </label>
        <div class="form-grid">
          <label v-for="field in fields" :key="field.key"
            >{{ field.label
            }}<input
              v-model.number="form[field.key]"
              type="number"
              :min="'min' in field ? field.min : undefined"
              :max="'max' in field ? field.max : undefined"
              :step="field.step"
              :disabled="simLoading"
              required
          /></label>
        </div>
        <div class="form-actions">
          <button type="submit" :disabled="simLoading">
            {{ simLoading ? '计算中…' : '提交单小时决策' }}</button
          ><button
            class="secondary"
            type="button"
            :disabled="simLoading"
            @click="applyPreset(sampleNeg)"
          >
            填入负价例</button
          ><button
            class="secondary"
            type="button"
            :disabled="simLoading"
            @click="applyPreset(samplePeak)"
          >
            填入尖峰例
          </button>
        </div>
      </form>
      <p v-if="simError" class="error" role="alert">{{ simError }}</p>
      <div v-if="simResult" class="result-card" aria-live="polite">
        <SourceBadge :mock="simResult.is_mock" :real="simRealBadge" example="示例策略" /><strong>{{
          simResult.action_name
        }}</strong>
        <p>
          算法：{{ simResult.algorithm }} · 状态 ID：{{ simResult.state_id }} · 动作 ID：{{
            simResult.action_id
          }}
        </p>
        <p>
          策略指令功率：<b>{{ num(simResult.power_mw, 1) }} MW</b>
        </p>
        <p v-if="!simResult.is_mock && isContinuousAlgo(simResult.algorithm)">
          采用连续 SOC 与 6 维实时输入解析评估边际储能价值（计入 95% 单程效率与 €2/MWh 退化成本）。
        </p>
        <p v-if="stale || simError" class="note">当前显示上一次的结果；请重新提交。</p>
      </div>
    </section>
  </div>
  <section v-if="data" class="panel">
    <h2>储能调度轨迹</h2>
    <p>{{ rows.length }} 个时点 · 测试集 · {{ data.recommended_algorithm }}</p>
    <template v-if="rows.length"
      ><ResearchChart
        :option="trajectory"
        class="trajectory"
        label="同一时间轴上的电价、动作前后电量与指令功率"
      /><label
        >选择轨迹时点<select v-model="timeIndex">
          <option v-for="(row, i) in rows" :key="i" :value="i">{{ row.timestamp }}</option>
        </select></label
      >
      <pre v-if="timeRow" class="trace-summary" aria-live="polite">{{ tooltipRow(timeIndex) }}</pre>
    </template>
    <p v-else class="empty">暂无轨迹点。</p>
  </section>
</template>
