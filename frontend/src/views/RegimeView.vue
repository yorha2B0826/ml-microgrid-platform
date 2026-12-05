<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import type { RegimeOverview } from "@/api/client";
import { useResearchQuery } from "@/api/useResearchQuery";
import ResearchChart from "@/components/ResearchChart.vue";

const method = ref("kmeans");
const startDate = ref("");
const endDate = ref("");
const { result, pending, error, load } = useResearchQuery<RegimeOverview>();
const refresh = () => load("/regime/overview", { method: method.value, start_date: startDate.value || undefined, end_date: endDate.value || undefined });
onMounted(refresh);

const colors = ["#245fe5", "#4c91a8", "#aa6471"];
const color = (id: number) => colors[id] ?? "#8795ac";
const candle = computed(() => ({
  legend: { data: ["沪深 300"], top: 0 },
  xAxis: { type: "category", data: result.value?.timeline.map(point => point.date) },
  yAxis: { type: "value", scale: true },
  series: [{
    type: "candlestick", name: "沪深 300", barMaxWidth: 20,
    data: result.value?.timeline.map(point => ({
      value: [point.open, point.close, point.low, point.high],
      itemStyle: { color: color(point.regime_id), color0: "#fff", borderColor: color(point.regime_id), borderColor0: color(point.regime_id) },
    })),
  }],
}));
const states = computed(() => [...new Map((result.value?.timeline ?? []).map(point => [point.regime_id, point.regime_label]))]);
const scatter = computed(() => {
  const points = result.value?.scatter_2d ?? [];
  const stateLabels = new Map(points.map(point => [point.regime_id, point.regime_label]));
  return {
    legend: { top: 0 }, tooltip: { trigger: "item", confine: true, renderMode: "richText" },
    xAxis: { type: "value", name: "PC1", nameLocation: "middle", nameGap: 24 },
    yAxis: { type: "value", name: "PC2" },
    grid: { left: 12, right: 18, top: 48, bottom: 30, containLabel: true },
    series: [...stateLabels].map(([id, name]) => ({
      type: "scatter", name, symbolSize: 9, itemStyle: { color: color(id) },
      data: points.filter(point => point.regime_id === id).map(point => ({ name: point.date, value: [point.x, point.y] })),
    })),
  };
});
const elbow = computed(() => ({
  color: ["#245fe5", "#4c91a8"], legend: { top: 0 },
  xAxis: { type: "category", data: result.value?.elbow_curve.map(point => `K = ${point.k}`) },
  yAxis: [{ type: "value", scale: true }, { type: "value", scale: true, splitLine: { show: false } }],
  series: [
    { type: "line", name: "SSE", data: result.value?.elbow_curve.map(point => point.sse) },
    { type: "line", name: "轮廓系数", yAxisIndex: 1, data: result.value?.elbow_curve.map(point => point.silhouette) },
  ],
}));
const metrics = [
  { key: "silhouette_score", label: "轮廓系数", format: (value: number) => value.toFixed(2) },
  { key: "avg_persistence_days", label: "平均持续时间", format: (value: number) => `${value.toFixed(1)} 日` },
  { key: "noise_ratio", label: "噪声占比", format: (value: number) => `${(value * 100).toFixed(1)}%` },
  { key: "panic_state_return_var", label: "恐慌状态收益方差", format: (value: number) => value.toFixed(5) },
];
</script>

<template>
  <section class="research">
    <header class="research-head"><div><h1>市场状态</h1><p>观察沪深 300 走势、状态变化与聚类分布。</p></div><span class="demo-badge">模拟数据</span></header>
    <form class="research-filters" @submit.prevent="refresh">
      <label>聚类方法 <select v-model="method"><option value="kmeans">K-Means</option><option value="hierarchical">层次聚类</option><option value="dbscan">DBSCAN</option><option value="gmm">GMM</option></select></label>
      <label>起始日期 <input v-model="startDate" type="date" :max="endDate || undefined"></label>
      <label>结束日期 <input v-model="endDate" type="date" :min="startDate || undefined"></label>
      <button :disabled="pending" type="submit">查看市场状态</button>
    </form>
    <div v-if="pending" class="research-state" role="status">正在读取市场状态…</div>
    <div v-else-if="error" class="research-state" role="alert">{{ error }} <button type="button" @click="refresh">重试</button></div>
    <template v-else-if="result">
      <dl class="research-stats"><div v-for="item in metrics" :key="item.key"><dt>{{ item.label }}</dt><dd>{{ result.metrics[item.key] == null ? "—" : item.format(result.metrics[item.key]) }}</dd></div></dl>
      <article class="research-panel"><h2>指数走势与市场状态</h2>
        <div v-if="states.length" class="regime-legend"><span v-for="[id, name] in states" :key="id"><i :style="{ background: color(id) }" />{{ name }}</span></div>
        <ResearchChart v-if="result.timeline.length" :option="candle" label="沪深 300 市场状态 K 线" /><p v-else>所选区间没有市场状态数据。</p>
      </article>
      <div class="research-grid">
        <article class="research-panel"><h2>PCA 二维分布</h2><p>同色点属于同一市场状态。</p><ResearchChart v-if="result.scatter_2d.length" :option="scatter" label="市场状态 PCA 散点" /><p v-else>所选区间没有投影数据。</p></article>
        <article class="research-panel"><h2>聚类数评估</h2><p>左轴为 SSE，右轴为轮廓系数。</p><ResearchChart v-if="result.elbow_curve.length" :option="elbow" label="SSE 肘部曲线和轮廓系数" /><p v-else>暂无聚类评估数据。</p></article>
      </div>
    </template>
  </section>
</template>

<style scoped>
.regime-legend { display: flex; gap: 8px 16px; flex-wrap: wrap; margin-top: 6px; color: var(--secondary); font-size: 12px; }
.regime-legend span { display: inline-flex; gap: 5px; align-items: center; }
.regime-legend i { width: 9px; height: 9px; border-radius: 2px; }
</style>
