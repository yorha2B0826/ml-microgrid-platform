<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import type { FactorAnalysis } from "@/api/client";
import { useResearchQuery } from "@/api/useResearchQuery";
import ResearchChart from "@/components/ResearchChart.vue";

const model = ref("lightgbm");
const metaModel = ref("rf");
const { result, pending, error, load } = useResearchQuery<FactorAnalysis>();
const refresh = () => load("/factors/analysis", { model: model.value, meta_model: metaModel.value, horizon: 5 });
onMounted(refresh);
watch([model, metaModel], refresh);

const metrics = [
  ["mean_ic", "平均 IC"], ["mean_rank_ic", "平均 Rank IC"], ["icir", "ICIR"],
  ["rank_icir", "Rank ICIR"], ["pr_auc", "PR-AUC"], ["roc_auc", "ROC-AUC"], ["brier_score", "Brier 分数"],
];
const charts = computed(() => {
  const data = result.value;
  if (!data) return [];
  const nav = data.quantile_nav;
  const groups = ["q1", "q2", "q3", "q4", "q5", "long_short"] as const;
  const importance = [...data.permutation_importance].sort((first, second) => second.mean_drop - first.mean_drop).slice(0, 8).reverse();
  const calibration = [...data.calibration_curve].sort((first, second) => first.prob_pred - second.prob_pred);
  return [
    { title: "选股相关性", note: "按交易日查看 IC 和 Rank IC。", empty: !data.ic_series.length, option: {
      color: ["#245fe5", "#69a6dd"], legend: { top: 0 },
      xAxis: { type: "category", data: data.ic_series.map(point => point.date.slice(5)) }, yAxis: { type: "value" },
      series: (["ic", "rank_ic"] as const).map((key, index) => ({ type: "bar", name: index ? "Rank IC" : "IC", data: data.ic_series.map(point => point[key]) })),
    } },
    { title: "五分组净值", note: "Q1 到 Q5 按选股分数从低到高排列。", empty: !nav.dates.length, option: {
      color: ["#a6b5cc", "#788cab", "#79abd7", "#51a8aa", "#245fe5", "#17396e"], legend: { top: 0 },
      xAxis: { type: "category", data: nav.dates.map(date => date.slice(5)) }, yAxis: { type: "value", scale: true },
      series: groups.map(key => ({ type: "line", name: key === "long_short" ? "多空" : key.toUpperCase(), showSymbol: nav.dates.length < 8, data: nav[key] })),
    } },
    { title: "置换重要性", note: "数值代表打乱该因子后评分的平均降幅。", empty: !importance.length, option: {
      grid: { left: 126, right: 22, top: 20, bottom: 30 },
      xAxis: { type: "value" }, yAxis: { type: "category", data: importance.map(item => item.factor), axisLabel: { width: 108, overflow: "truncate" } },
      tooltip: { trigger: "item", confine: true, renderMode: "richText" },
      series: [{ type: "bar", itemStyle: { color: "#245fe5" }, data: importance.map(item => ({ name: item.factor, value: item.mean_drop })) }],
    } },
    { title: "胜率校准", note: "横轴为预测概率，纵轴为实际命中率。", empty: !calibration.length, option: {
      color: ["#94a7c4", "#245fe5"], legend: { top: 0 },
      xAxis: { type: "value", min: 0, max: 1 }, yAxis: { type: "value", min: 0, max: 1 },
      tooltip: { trigger: "item", confine: true, renderMode: "richText" },
      series: [
        { type: "line", name: "理想校准", symbol: "none", lineStyle: { type: "dashed" }, data: [[0, 0], [1, 1]] },
        { type: "line", name: "模型校准", symbolSize: 8, data: calibration.map(point => ({ name: `${point.count} 条样本`, value: [point.prob_pred, point.prob_true] })) },
      ],
    } },
  ];
});
</script>

<template>
  <section class="research">
    <header class="research-head"><div><h1>因子分析</h1><p>检视多因子选股与信号过滤的评估结果。演示阶段各模型共用一组示例。</p></div><span class="demo-badge">模拟数据</span></header>
    <div class="research-filters">
      <label>选股模型 <select v-model="model"><option value="lightgbm">LightGBM</option><option value="gbdt">GBDT</option><option value="ridge">Ridge</option><option value="elasticnet">ElasticNet</option></select></label>
      <label>信号分类 <select v-model="metaModel"><option value="rf">随机森林</option><option value="lr">逻辑回归</option><option value="svm">SVM</option></select></label>
    </div>
    <div v-if="pending" class="research-state" role="status">正在读取评估结果…</div>
    <div v-else-if="error" class="research-state" role="alert">{{ error }} <button type="button" @click="refresh">重试</button></div>
    <template v-else-if="result">
      <dl class="research-stats"><div><dt>预测周期</dt><dd>{{ result.horizon }} 日</dd></div><div v-for="[key, label] in metrics" :key="key"><dt>{{ label }}</dt><dd>{{ result.summary[key]?.toFixed(3) ?? "—" }}</dd></div></dl>
      <div class="research-grid"><article v-for="chart in charts" :key="chart.title" class="research-panel"><h2>{{ chart.title }}</h2><p>{{ chart.note }}</p><ResearchChart v-if="!chart.empty" :option="chart.option" :label="chart.title" /><p v-else>暂无数据。</p></article></div>
    </template>
  </section>
</template>
