<script setup lang="ts">
import { BarChart, CandlestickChart, HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import { init, use, type ECharts, type EChartsCoreOption } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { onBeforeUnmount, onMounted, ref, watch } from "vue";

use([BarChart, CandlestickChart, HeatmapChart, LineChart, ScatterChart, GridComponent,
  LegendComponent, TooltipComponent, VisualMapComponent, CanvasRenderer]);

const props = defineProps<{ option: EChartsCoreOption; label: string }>();
const host = ref<HTMLDivElement>();
let chart: ECharts | undefined;
let observer: ResizeObserver | undefined;

function draw() {
  chart?.setOption({
    animation: false,
    textStyle: { color: "#536783", fontFamily: "Segoe UI, Microsoft YaHei, sans-serif" },
    grid: { left: 12, right: 18, top: 38, bottom: 20, containLabel: true },
    lineStyle: { width: 2 },
    tooltip: { trigger: "axis", confine: true, renderMode: "richText", valueFormatter: (value: unknown) =>
      typeof value === "number" ? value.toFixed(3) : String(value ?? "—") },
    ...props.option,
  }, { notMerge: true });
}

onMounted(() => {
  if (!host.value) return;
  chart = init(host.value);
  draw();
  observer = new ResizeObserver(() => chart?.resize());
  observer.observe(host.value);
});
watch(() => props.option, draw);
onBeforeUnmount(() => {
  observer?.disconnect();
  chart?.dispose();
});
</script>

<template>
  <div ref="host" class="factor-chart" role="img" :aria-label="label" />
</template>

<style scoped>
.factor-chart { width: 100%; height: 268px; }
</style>
