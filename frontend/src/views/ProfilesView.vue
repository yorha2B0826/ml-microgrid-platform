<script setup lang="ts">
import { computed, ref } from 'vue'
import { api, num, pct } from '../api/client'
import { useResearch } from '../api/useResearch'
import ResearchChart from '../components/ResearchChart.vue'
import LoadState from '../components/LoadState.vue'
import SourceBadge from '../components/SourceBadge.vue'
const { data, error, loading, reload } = useResearch(api.profiles)
const label = ref<'kmeans_cluster' | 'dbscan_cluster'>('kmeans_cluster')
const noiseCross = 'path://M1,0 L5,4 L9,0 L10,1 L6,5 L10,9 L9,10 L5,6 L1,10 L0,9 L4,5 L0,1 Z'
const scatter = computed(() => {
  const rows = data.value?.scatter_test ?? []
  const clusters = [...new Set(rows.map((row) => row[label.value]))].sort((a, b) => a - b)
  return {
    xAxis: { name: 'PC1', type: 'value' },
    yAxis: { name: 'PC2', type: 'value' },
    legend: { type: 'scroll' },
    tooltip: {
      trigger: 'item',
      confine: true,
      renderMode: 'richText',
      formatter: ({ data: point }: { data: [number, number, number] }) => {
        const row = rows[point[2]]
        return `${row.date} · ${label.value === 'dbscan_cluster' && row[label.value] === -1 ? '噪声' : `簇 ${row[label.value]}`}\nPC1 ${num(row.pc1)} / PC2 ${num(row.pc2)}\n负荷 ${num(row.mean_load_mw, 0)} MW · 电价 ${num(row.mean_price_eur_mwh, 1)} EUR/MWh`
      },
    },
    // 同一行的 PCA 坐标不随标签切换变化；仅按当前算法重分组。
    series: clusters.map((cluster) => ({
      name: label.value === 'dbscan_cluster' && cluster === -1 ? '噪声 (−1)' : `簇 ${cluster}`,
      type: 'scatter',
      symbolSize: 11,
      ...(label.value === 'dbscan_cluster' && cluster === -1
        ? { symbol: noiseCross, itemStyle: { color: '#875300' } }
        : {}),
      data: rows.flatMap((row, i) => (row[label.value] === cluster ? [[row.pc1, row.pc2, i]] : [])),
    })),
  }
})
// 保留缺失点对应的 K，不用零值或跨点连线替代不可计算的分数。
const hasSweepScore = computed(() => data.value?.kmeans.sweep.some((row) => row.val_silhouette != null))
const sweep = computed(() => ({
  xAxis: {
    type: 'category',
    name: 'K',
    data: data.value?.kmeans.sweep.map((row) => String(row.k)) || [],
  },
  yAxis: { type: 'value', name: '验证轮廓系数' },
  tooltip: { trigger: 'axis' },
  series: [
    {
      name: '验证轮廓系数',
      type: 'line',
      connectNulls: false,
      data: data.value?.kmeans.sweep.map((row) => row.val_silhouette) || [],
    },
  ],
}))
</script>
<template>
  <section class="page-title">
    <h1>运行态分析</h1>
  </section>
  <LoadState :error="error" :loading="loading && !data" @retry="reload" />
  <template v-if="data"
    ><div class="grid">
      <section class="panel">
        <div class="panel-header">
          <div>
            <h2>测试集运行态散点</h2>
          </div>
          <label class="switch"
            >标签<select v-model="label">
              <option value="kmeans_cluster">K-Means</option>
              <option value="dbscan_cluster">DBSCAN</option>
            </select></label
          >
        </div>
        <ResearchChart
          v-if="data.scatter_test.length"
          :option="scatter"
          label="测试集 PCA 运行态散点图"
        />
        <p v-else class="empty">暂无散点样本。</p>
        <div class="source-line">
          <SourceBadge :mock="data.is_mock" real="真实回测" example="示例报告" /><span
            >{{ data.scatter_test.length }} 个点 · 总解释方差
            {{ pct(data.pca.total_explained_variance) }}</span
          >
        </div>
      </section>
      <section class="panel">
        <h2>参数与质量</h2>
        <dl>
          <div>
            <dt>PC1 / PC2</dt>
            <dd>{{ data.pca.explained_variance_ratio.map((value) => pct(value)).join(' / ') }}</dd>
          </div>
          <div>
            <dt>选定 K</dt>
            <dd>{{ data.kmeans.selected_k }}</dd>
          </div>
          <div>
            <dt>DBSCAN eps</dt>
            <dd>{{ num(data.dbscan.selected_eps, 2) }}</dd>
          </div>
          <div>
            <dt>min_samples</dt>
            <dd>{{ data.dbscan.selected_min_samples }}</dd>
          </div>
          <div>
            <dt>DBSCAN 覆盖</dt>
            <dd>{{ pct(data.dbscan.test.coverage) }}</dd>
          </div>
        </dl>
      </section>
    </div>
    <section class="panel">
      <h2>模型评估指标</h2>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>时期</th>
              <th>K-Means 轮廓</th>
              <th>Davies–Bouldin</th>
              <th>Calinski–Harabasz</th>
              <th>DBSCAN 轮廓</th>
              <th>覆盖率</th>
              <th>正常簇数</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="period in ['val', 'test'] as const" :key="period">
              <th scope="row">{{ period === 'val' ? '验证集' : '测试集' }}</th>
              <td>{{ num(data.kmeans[period].silhouette, 3) }}</td>
              <td>{{ num(data.kmeans[period].davies_bouldin) }}</td>
              <td>{{ num(data.kmeans[period].calinski_harabasz, 1) }}</td>
              <td>{{ num(data.dbscan[period].silhouette, 3) }}</td>
              <td>{{ pct(data.dbscan[period].coverage) }}</td>
              <td>{{ data.dbscan[period].n_clusters }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>测试集噪声：{{ data.dbscan.test.noise_days }} 天。</p>
    </section>
    <section class="panel">
      <h2>K-Means 调参轨迹</h2>
      <p>仅用验证集选择 K，测试集只评估最终模型。不可计算的指标显示为「—」。</p>
      <ResearchChart v-if="hasSweepScore" :option="sweep" label="K-Means 验证轮廓系数曲线" />
      <p v-else class="empty">暂无可计算的验证轮廓系数。</p>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>K</th>
              <th>验证轮廓</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in data.kmeans.sweep" :key="row.k">
              <th>{{ row.k }}</th>
              <td>{{ num(row.val_silhouette, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <section class="panel">
      <h2>测试集簇画像</h2>
      <p v-if="!data.cluster_profiles_test.length" class="empty">暂无样本。</p>
      <div v-else class="scroll">
        <table>
          <thead>
            <tr>
              <th>簇</th>
              <th>天数</th>
              <th>周末占比</th>
              <th>均负荷</th>
              <th>均新能源</th>
              <th>均价</th>
              <th>日内价差</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in data.cluster_profiles_test" :key="row.cluster_id">
              <th>{{ row.name }}</th>
              <td>{{ row.test_days }}</td>
              <td>{{ pct(row.weekend_share) }}</td>
              <td>{{ num(row.mean_load_mw, 1) }} MW</td>
              <td>{{ num(row.mean_renewable_mw, 1) }} MW</td>
              <td>{{ num(row.mean_price_eur_mwh, 2) }} €</td>
              <td>{{ num(row.daily_price_spread_eur_mwh, 2) }} €</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section></template
  >
</template>
