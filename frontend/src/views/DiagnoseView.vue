<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import type { StockDiagnosis } from "@/api/client";
import { useResearchQuery } from "@/api/useResearchQuery";
import ResearchChart from "@/components/ResearchChart.vue";

const symbol = ref("sh.600519");
const tradeDate = ref("2026-12-02");
const policy = ref("q_learning");
const { result, pending, error, load } = useResearchQuery<StockDiagnosis>();
const refresh = () => load(`/diagnose/${encodeURIComponent(symbol.value.trim())}`, { trade_date: tradeDate.value, rl_policy: policy.value });
onMounted(refresh);

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const waterfall = computed(() => {
  const data = result.value?.shap_waterfall;
  const features = data?.features ?? [];
  const levels = [data?.base_value ?? 0];
  for (const feature of features) levels.push(levels[levels.length - 1] + feature.shap_value);
  const labels = ["基准值", ...features.map(item => item.name), "最终值"];
  return {
    grid: { left: 118, right: 24, top: 15, bottom: 30 },
    xAxis: { type: "value" }, yAxis: { type: "category", inverse: true, data: labels, axisLabel: { width: 103, overflow: "truncate" } },
    tooltip: { trigger: "item", confine: true, renderMode: "richText" },
    series: [
        { type: "bar", stack: "shap", silent: true, itemStyle: { color: "transparent" }, data: [0, ...features.map((_, index) => Math.min(levels[index], levels[index + 1])), 0] },
      { type: "bar", stack: "shap", name: "归因贡献", data: [
        { name: "基准值", value: levels[0], itemStyle: { color: "#17396e" } },
        ...features.map(feature => ({ name: `${feature.name} (${feature.shap_value >= 0 ? "+" : ""}${feature.shap_value.toFixed(3)})`, value: Math.abs(feature.shap_value), itemStyle: { color: feature.shap_value >= 0 ? "#245fe5" : "#aa6471" } })),
        { name: "最终值", value: levels[levels.length - 1], itemStyle: { color: "#17396e" } },
      ] },
    ],
  };
});
const qValues = computed(() => ({
  grid: { left: 12, right: 18, top: 20, bottom: 20, containLabel: true },
  xAxis: { type: "category", data: ["0%", "30%", "70%", "100%"] }, yAxis: { type: "value" },
  series: [{ type: "bar", name: "Q 值", barMaxWidth: 34, itemStyle: { color: "#245fe5" }, data: result.value?.rl_decision.q_values }],
}));
</script>

<template>
  <section class="research">
    <header class="research-head"><div><h1>单股诊断</h1><p>在同一交易日查看市场状态、选股信号和仓位决策。</p></div><span class="demo-badge">模拟数据</span></header>
    <form class="research-filters" @submit.prevent="refresh">
      <label>股票代码 <input v-model.trim="symbol" placeholder="sh.600519" required></label>
      <label>交易日期 <input v-model="tradeDate" type="date" required></label>
      <label>仓位策略 <select v-model="policy"><option value="q_learning">Q-Learning</option><option value="sarsa">SARSA</option></select></label>
      <button type="submit" :disabled="pending">查看诊断</button>
    </form>
    <div v-if="pending" class="research-state" role="status">正在读取诊断结果…</div>
    <div v-else-if="error" class="research-state" role="alert">{{ error }} <button type="button" @click="refresh">重试</button></div>
    <template v-else-if="result">
      <div class="research-panel"><h2>{{ result.name }} · {{ result.symbol }}</h2><p>{{ result.trade_date }} · 演示信号，不代表该股票的真实诊断。</p></div>
      <dl class="research-stats">
        <div><dt>市场状态</dt><dd>{{ result.regime.regime_label }}</dd></div>
        <div><dt>选股得分</dt><dd>{{ result.alpha.score.toFixed(2) }}</dd></div>
        <div><dt>选股分位</dt><dd>{{ percent(result.alpha.rank_pct) }}</dd></div>
        <div><dt>信号胜率</dt><dd>{{ percent(result.meta.win_prob) }}</dd></div>
        <div><dt>过滤结果</dt><dd>{{ result.meta.passed_filter ? "通过" : "未通过" }}</dd></div>
        <div><dt>组合目标仓位</dt><dd>{{ percent(result.rl_decision.target_gross_position) }}</dd></div>
        <div><dt>建议单股权重</dt><dd>{{ percent(result.rl_decision.suggested_stock_weight) }}</dd></div>
      </dl>
      <div class="research-grid">
        <article class="research-panel"><h2>SHAP 瀑布图</h2><p>从基准值出发，展示各因子如何推高或拉低模型输出。</p><ResearchChart v-if="result.shap_waterfall.features.length" :option="waterfall" label="SHAP 因子贡献瀑布图" /><p v-else>暂无因子归因数据。</p></article>
        <article class="research-panel"><h2>仓位动作评分</h2><p>{{ result.rl_decision.state_label }}</p><ResearchChart v-if="result.rl_decision.q_values.length" :option="qValues" label="四档仓位的 Q 值" /><p v-else>暂无动作评分。</p></article>
      </div>
    </template>
  </section>
</template>
