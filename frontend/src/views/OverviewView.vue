<script setup lang="ts">
import { computed, ref } from 'vue'
import { api, num, pct } from '../api/client'
import { useResearch } from '../api/useResearch'
import ResearchChart from '../components/ResearchChart.vue'
import LoadState from '../components/LoadState.vue'
import SourceBadge from '../components/SourceBadge.vue'
const { data: dataset, error, loading, reload } = useResearch(api.dataset)
const {
  data: health,
  error: healthError,
  loading: healthLoading,
  reload: reloadHealth,
} = useResearch(api.health)
const {
  data: profiles,
  error: profileError,
  loading: profileLoading,
  reload: reloadProfiles,
} = useResearch(api.profiles)
const {
  data: prediction,
  error: predictionError,
  loading: predictionLoading,
  reload: reloadPrediction,
} = useResearch(api.prediction)
const {
  data: dispatch,
  error: dispatchError,
  loading: dispatchLoading,
  reload: reloadDispatch,
} = useResearch(api.dispatch)
const selectedClassifier = computed(() =>
  prediction.value?.high_price_classification.models.find(
    (row) => row.model === prediction.value?.high_price_classification.selected_model,
  ),
)
const selectedStrategy = computed(() =>
  dispatch.value?.strategies.find((row) => row.strategy === dispatch.value?.recommended_algorithm),
)
const splits = [
  ['train', '训练 2015—18'],
  ['validation', '验证 2019'],
  ['test', '测试 2020'],
] as const
const selected = ref('test')
const selectedSplit = computed(() => dataset.value?.splits[selected.value])
const splitChart = computed(() => ({
  xAxis: { type: 'category', data: splits.map(([, name]) => name) },
  // 负价小时是总样本的子集；右轴只用于让较小的数量可读。
  yAxis: [
    { type: 'value', name: '总小时' },
    { type: 'value', name: '负价小时' },
  ],
  legend: { data: ['总小时', '负价小时'] },
  series: [
    {
      name: '总小时',
      type: 'bar',
      barMaxWidth: 52,
      itemStyle: { borderRadius: [5, 5, 0, 0] },
      data: splits.map(([key]) => ({
        value: dataset.value?.splits[key]?.hours,
        itemStyle: { opacity: selected.value === key ? 1 : 0.48 },
      })),
    },
    {
      name: '负价小时',
      type: 'line',
      yAxisIndex: 1,
      data: splits.map(([key]) => dataset.value?.splits[key]?.negative_price_hours),
    },
  ],
}))
</script>
<template>
  <header class="overview-head"><div><h1>电网总览</h1><p v-if="dataset" class="date-range">{{ dataset.start_local.slice(0, 10) }} — {{ dataset.end_local.slice(0, 10) }}</p></div></header>
  <section class="kpis" aria-label="核心指标">
    <div>
      <small>样本总量 · 小时</small><strong>{{ num(dataset?.total_hours, 0) }}</strong
      ><span v-if="dataset">实测 CSV</span
      ><LoadState v-else :error="error" :loading="loading" @retry="reload" />
    </div>
    <div>
      <small>K-Means 测试轮廓系数</small><strong>{{ num(profiles?.kmeans.test.silhouette, 3) }}</strong
      ><SourceBadge :mock="profiles?.is_mock" real="真实报告" example="示例报告" /><LoadState
        :error="profileError"
        :loading="profileLoading"
        @retry="reloadProfiles"
      />
    </div>
    <div>
      <small>分类器 AUC · 测试集</small><strong>{{ num(selectedClassifier?.test_auc, 3) }}</strong
      ><SourceBadge :mock="prediction?.is_mock" real="真实报告" example="示例报告" /><LoadState
        :error="predictionError"
        :loading="predictionLoading"
        @retry="reloadPrediction"
      />
    </div>
    <div>
      <small>策略净收益 · 测试集（EUR）</small
      ><strong>{{ num(selectedStrategy?.test.net_profit_eur, 0) }}</strong
      ><span class="kpi-meta"
        ><SourceBadge :mock="dispatch?.is_mock" real="真实回测" example="示例回测" /><span
          v-if="selectedStrategy"
          >{{ pct(selectedStrategy.test.oracle_capture_ratio) }} Oracle ·
          {{ dispatch?.recommended_algorithm }}</span
        ></span
      ><LoadState
        :error="dispatchError"
        :loading="dispatchLoading"
        @retry="reloadDispatch"
      />
    </div>
  </section>
  <div class="grid">
    <section class="panel">
      <h2>样本分布</h2>
      <template v-if="dataset"
        ><div class="segmented controls" aria-label="选择数据切分">
          <button
            v-for="[key, name] in splits"
            :key="key"
            type="button"
            :aria-pressed="selected === key"
            @click="selected = key"
          >
            {{ name }}
          </button>
        </div>
        <ResearchChart :option="splitChart" label="训练、验证、测试总小时及负价小时" />
        <p v-if="selectedSplit" aria-live="polite">
          选中：{{ selectedSplit.start }} 至 {{ selectedSplit.end }} ·
          {{ num(selectedSplit.hours, 0) }} 小时 ·
          {{ num(selectedSplit.negative_price_hours, 0) }} 小时负价
        </p></template
      >
    </section>
    <section class="panel">
      <h2>数据与报告来源</h2>
      <dl v-if="dataset">
        <div>
          <dt>来源</dt>
          <dd>
            <a class="text-link" :href="dataset.source_url" target="_blank" rel="noreferrer"
              >{{ dataset.region }} ↗</a
            >
          </dd>
        </div>
        <div>
          <dt>许可</dt>
          <dd>{{ dataset.license }}</dd>
        </div>
        <div>
          <dt>负价小时</dt>
          <dd>{{ num(dataset.negative_price_hours, 0) }}</dd>
        </div>
        <div>
          <dt>电价范围 EUR/MWh</dt>
          <dd>{{ dataset.price_range_eur_mwh.map((item) => num(item)).join(' 至 ') }}</dd>
        </div>
      </dl>
      <details v-if="dataset">
        <summary>查看 SHA-256</summary>
        <code class="checksum">{{ dataset.sha256 }}</code>
      </details>
      <p v-if="health" class="note">
        报告就绪：{{
          Object.values(health.models_ready).filter(Boolean).length
        }}/3
      </p>
      <LoadState :error="healthError" :loading="healthLoading" @retry="reloadHealth" />
    </section>
  </div>
  <section v-if="dataset" class="panel">
    <h2>分组统计</h2>
    <div class="scroll" tabindex="0" aria-label="切分明细表">
      <table>
        <thead>
          <tr>
            <th>切分</th>
            <th>起始</th>
            <th>结束</th>
            <th>小时</th>
            <th>负价小时</th>
            <th>均价 EUR/MWh</th>
            <th>均负荷 MW</th>
            <th>新能源占比</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="[key, name] in splits" :key="key" :class="{ highlight: selected === key }">
            <th scope="row">{{ name }}</th>
            <td>{{ dataset.splits[key].start }}</td>
            <td>{{ dataset.splits[key].end }}</td>
            <td>{{ num(dataset.splits[key].hours, 0) }}</td>
            <td>{{ num(dataset.splits[key].negative_price_hours, 0) }}</td>
            <td>{{ num(dataset.splits[key].mean_price_eur_mwh) }}</td>
            <td>{{ num(dataset.splits[key].mean_load_mw, 1) }}</td>
            <td>{{ pct(dataset.splits[key].renewable_share) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
