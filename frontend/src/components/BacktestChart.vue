<script setup lang="ts">
import { LineChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { init, use, type ECharts, type EChartsCoreOption } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { BacktestResult } from "@/api/client";

use([LineChart, GridComponent, TooltipComponent, CanvasRenderer]);

const props = defineProps<{
  curves: BacktestResult["curves"];
  view: "nav" | "drawdown" | "position";
}>();
const host = ref<HTMLDivElement>();
let chart: ECharts | undefined;
let resize: ResizeObserver | undefined;
const palette = { strategy: "#245fe5", benchmark: "#7688a8" };

function draw() {
  const { curves, view } = props;
  const isNAV = view === "nav";
  const format = (value: unknown) => {
    const number = Number(value);
    return isNAV ? number.toFixed(3) : `${(number * 100).toFixed(1)}%`;
  };
  const primary = {
    nav: ["策略净值", curves.strategy_nav],
    drawdown: ["策略回撤", curves.drawdown],
    position: ["仓位比例", curves.position_ratio],
  }[view];
  const option: EChartsCoreOption = {
    animation: false,
    grid: { left: 62, right: 25, top: 20, bottom: 38 },
    tooltip: {
      trigger: "axis", confine: true, renderMode: "richText", valueFormatter: format,
      axisPointer: { type: "line", lineStyle: { color: "#92a6c8", type: "dashed" } },
    },
    xAxis: {
      type: "category", data: curves.dates, boundaryGap: false,
      axisLine: { lineStyle: { color: "#d8e3f2" } }, axisTick: { show: false },
      axisLabel: { color: "#536783", hideOverlap: true, margin: 13, formatter: (date: string) => date.slice(5) },
    },
    yAxis: {
      type: "value", scale: isNAV, splitNumber: 5,
      ...(view === "position" ? { min: 0, max: 1 } : {}),
      axisLabel: { color: "#536783", formatter: format },
      splitLine: { lineStyle: { color: "#e5edf8" } },
    },
    series: [
      {
        name: primary[0], type: "line", data: primary[1], showSymbol: false,
        step: view === "position" ? "end" : false,
        lineStyle: { width: 2.6, color: palette.strategy }, itemStyle: { color: palette.strategy },
        areaStyle: { color: "#e6efff", opacity: 0.8 },
      },
      ...(isNAV ? [{
        name: "沪深 300 基准", type: "line", data: curves.benchmark_nav, showSymbol: false,
        lineStyle: { width: 1.8, type: "dashed", color: palette.benchmark },
        itemStyle: { color: palette.benchmark },
      }] : []),
    ],
  };
  chart?.setOption(option, { notMerge: true });
}

onMounted(() => {
  if (!host.value) return;
  chart = init(host.value);
  resize = new ResizeObserver(() => chart?.resize());
  resize.observe(host.value);
  draw();
});
watch(() => [props.curves, props.view], draw);
onBeforeUnmount(() => {
  resize?.disconnect();
  chart?.dispose();
});
</script>

<template>
  <div ref="host" class="chart" role="img" :aria-label="({
    nav: '策略净值与沪深 300 基准曲线', drawdown: '策略回撤曲线', position: '策略仓位曲线',
  })[view]" />
</template>

<style scoped>
.chart { height: 326px; width: 100%; }
@media (max-width: 600px) { .chart { height: 260px; } }
</style>
