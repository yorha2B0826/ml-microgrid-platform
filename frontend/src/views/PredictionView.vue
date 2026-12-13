<script setup lang="ts">
import { computed, ref } from 'vue'
import { api, num, sortByTime } from '../api/client'
import { useResearch } from '../api/useResearch'
import ResearchChart from '../components/ResearchChart.vue'
import LoadState from '../components/LoadState.vue'
import SourceBadge from '../components/SourceBadge.vue'
const { data, error, loading, reload } = useResearch(api.prediction)
const period = ref<'val' | 'test'>('test')
const forecastRows = computed(() => sortByTime(data.value?.sample_week_price_forecast || []))
// Tooltip 从同一条原始记录读取双线与有符号误差，不依赖图例开关。
const forecast = computed(() => ({
  xAxis: {
    type: 'category',
    data: forecastRows.value.map((point) => point.timestamp),
    axisLabel: { formatter: (text: string) => text.slice(5, 16).replace('T', ' ') },
  },
  yAxis: { type: 'value', name: 'EUR/MWh' },
  legend: { data: ['实测电价', '预测电价'] },
  tooltip: {
    trigger: 'axis',
    confine: true,
    renderMode: 'richText',
    formatter: (items: { dataIndex: number }[]) => {
      const row = forecastRows.value[items[0]?.dataIndex]
      return row
        ? `${row.timestamp} · EUR/MWh\n实测 ${num(row.actual_price)}\n预测 ${num(row.predicted_price)}\n预测−实测 ${num(row.predicted_price - row.actual_price)}`
        : ''
    },
  },
  series: [
    { name: '实测电价', type: 'line', data: forecastRows.value.map((point) => point.actual_price) },
    {
      name: '预测电价',
      type: 'line',
      lineStyle: { type: 'dashed' },
      data: forecastRows.value.map((point) => point.predicted_price),
    },
  ],
}))
const maxError = computed(() =>
  forecastRows.value.length
    ? forecastRows.value.reduce(
        (best, point) =>
          Math.abs(point.predicted_price - point.actual_price) >
          Math.abs(best.predicted_price - best.actual_price)
            ? point
            : best,
        forecastRows.value[0],
      )
    : undefined,
)
</script>
<template>
  <section class="page-title">
    <h1>市场预测</h1>
  </section>
  <LoadState :error="error" :loading="loading && !data" @retry="reload" /><template v-if="data"
    ><div class="toolbar">
      <SourceBadge :mock="data.is_mock" real="真实回测" example="示例报告" />
      <div class="segmented">
        <button type="button" :aria-pressed="period === 'val'" @click="period = 'val'">验证集</button
        ><button type="button" :aria-pressed="period === 'test'" @click="period = 'test'">测试集</button>
      </div>
    </div>
    <section class="panel">
      <div class="panel-header">
        <div>
          <h2>典型周电价</h2>
          <p>{{ forecastRows.length }} 个时点 · EUR/MWh</p>
        </div>
        <span v-if="maxError" class="source-badge warning"
          >最大偏差 {{ num(maxError.predicted_price - maxError.actual_price, 1) }} EUR/MWh</span
        >
      </div>
      <p v-if="maxError">最大绝对偏差出现在 {{ maxError.timestamp }}。</p>
      <ResearchChart v-if="forecastRows.length" :option="forecast" label="典型周实测与预测电价" />
      <p v-else class="empty">暂无周序列，报告未提供可绘制点。</p>
      <details><summary>逐时明细</summary><div class="scroll">
        <table>
          <thead>
            <tr>
              <th>时间</th>
              <th>实测</th>
              <th>预测</th>
              <th>预测−实测</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="point in forecastRows" :key="point.timestamp">
              <th>{{ point.timestamp }}</th>
              <td>{{ num(point.actual_price, 1) }}</td>
              <td>{{ num(point.predicted_price, 1) }}</td>
              <td>{{ num(point.predicted_price - point.actual_price, 1) }}</td>
            </tr>
          </tbody>
        </table>
      </div></details>
    </section>
    <section class="panel">
      <h2>高电价尖峰预警</h2>
      <p>
        入选模型：{{ data.high_price_classification.selected_model }} · 阈值
        {{ num(data.high_price_classification.selected_threshold, 3) }}
      </p>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>模型</th>
              <th>{{ period.toUpperCase() }} AUC</th>
              <th>{{ period.toUpperCase() }} AP</th>
              <th>{{ period.toUpperCase() }} F1</th>
              <th v-if="period === 'test'">TEST Brier</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="row in data.high_price_classification.models"
              :key="row.model"
              :class="{ highlight: row.model === data.high_price_classification.selected_model }"
            >
              <th>{{ row.model }}</th>
              <td>{{ num(row[`${period}_auc`], 3) }}</td>
              <td>{{ num(row[`${period}_ap`], 3) }}</td>
              <td>{{ num(row[`${period}_f1`], 3) }}</td>
              <td v-if="period === 'test'">{{ num(row.test_brier, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <div class="three">
      <section class="panel">
        <h2>电价回归</h2>
        <p>单位：EUR/MWh · 入选 {{ data.price_regression.selected_model }}</p>
        <div class="scroll">
          <table>
            <thead>
              <tr>
                <th>模型</th>
                <th>{{ period.toUpperCase() }} MAE</th>
                <th>{{ period.toUpperCase() }} R²</th>
                <th v-if="period === 'test'">TEST RMSE</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="row in data.price_regression.models"
                :key="row.model"
                :class="{ highlight: row.model === data.price_regression.selected_model }"
              >
                <th>{{ row.model }}</th>
                <td>{{ num(row[`${period}_mae_eur_mwh`], 2) }}</td>
                <td>{{ num(row[`${period}_r2`], 3) }}</td>
                <td v-if="period === 'test'">{{ num(row.test_rmse_eur_mwh, 2) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
      <section class="panel">
        <h2>净负荷回归</h2>
        <p>单位：MW · 入选 {{ data.net_load_regression.selected_model }}</p>
        <div class="scroll">
          <table>
            <thead>
              <tr>
                <th>模型</th>
                <th>{{ period.toUpperCase() }} MAE</th>
                <th>{{ period.toUpperCase() }} R²</th>
                <th v-if="period === 'test'">TEST RMSE</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="row in data.net_load_regression.models"
                :key="row.model"
                :class="{ highlight: row.model === data.net_load_regression.selected_model }"
              >
                <th>{{ row.model }}</th>
                <td>{{ num(row[`${period}_mae_mw`], 1) }}</td>
                <td>{{ num(row[`${period}_r2`], 3) }}</td>
                <td v-if="period === 'test'">{{ num(row.test_rmse_mw, 1) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
</template
  >
</template>
