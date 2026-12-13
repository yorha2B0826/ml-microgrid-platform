<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { init, use, type ECharts, type EChartsCoreOption } from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import {
  AxisPointerComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { colors } from '../api/client'
use([
  BarChart,
  LineChart,
  ScatterChart,
  GridComponent,
  LegendComponent,
  TooltipComponent,
  AxisPointerComponent,
  DataZoomComponent,
  MarkLineComponent,
  CanvasRenderer,
])
const props = defineProps<{ option: EChartsCoreOption; label: string }>()
const element = ref<HTMLDivElement>()
let chart: ECharts | undefined
let observer: ResizeObserver | undefined
// 页面只传入选项，统一在这里初始化、响应尺寸变化并释放实例。
function render() {
  chart?.setOption(
    {
      animation: false,
      color: colors,
      grid: { left: 58, right: 28, top: 52, bottom: 48, containLabel: true },
      tooltip: { trigger: 'axis', confine: true, renderMode: 'richText' },
      ...props.option,
    },
    { notMerge: true },
  )
}
onMounted(() => {
  chart = init(element.value!)
  render()
  observer = new ResizeObserver(() => chart?.resize())
  observer.observe(element.value!)
})
watch(() => props.option, render)
onBeforeUnmount(() => {
  observer?.disconnect()
  chart?.dispose()
})
</script>
<template><div ref="element" class="chart" role="img" :aria-label="label"></div></template>
