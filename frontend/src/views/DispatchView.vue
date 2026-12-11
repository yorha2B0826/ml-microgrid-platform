<script setup lang="ts">
import { ref } from 'vue'
import { api, num, pct, type DispatchSimResult } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.dispatch)
const simResult = ref<DispatchSimResult | null>(null)
const simError = ref<string | null>(null)

async function runSampleSim() {
  simError.value = null
  try {
    simResult.value = await api.simulateDispatch({
      soc_mwh: 0.6,
      hour: 3,
      price_now_eur_mwh: -5.0,
      roll_mean_24h_eur_mwh: 26.0,
      pred_mean_6h_eur_mwh: 22.0,
      pred_mean_24h_eur_mwh: 29.0,
    })
  } catch (e) {
    simError.value = e instanceof Error ? e.message : '仿真请求失败'
  }
}
</script>

<template>
  <section class="panel">
    <h2>成员 3：强化学习（2 MWh / 0.5 MW 储能电站跨时段套利调度）</h2>
    <p v-if="data?.is_mock">当前展示为 Mock 占位数据，待成员 3 运行 <code>make train-rl</code> 产出真实 <code>dispatch.json</code> 后自动切换。TODO (成员 4)：补充收益柱状图、LP Oracle 对比与 168h 电价-SOC 联动轨迹图。</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div v-if="data" class="scroll">
      <table>
        <thead><tr><th>策略</th><th>类别</th><th>VAL 净收益 (€)</th><th>VAL 上限捕获</th><th>TEST 净收益 (€)</th><th>TEST 上限捕获</th><th>TEST 循环数</th><th>单循环收益 (€)</th></tr></thead>
        <tbody>
          <tr v-for="row in data.strategies" :key="row.strategy">
            <th>{{ row.strategy }}</th>
            <td>{{ row.category }}</td>
            <td>{{ num(row.val.net_profit_eur, 1) }}</td>
            <td>{{ pct(row.val.oracle_capture_ratio) }}</td>
            <td>{{ num(row.test.net_profit_eur, 1) }}</td>
            <td>{{ pct(row.test.oracle_capture_ratio) }}</td>
            <td>{{ num(row.test.equivalent_cycles, 1) }}</td>
            <td>{{ num(row.test.profit_per_cycle_eur, 2) }}</td>
          </tr>
        </tbody>
      </table>
      <p style="margin-top: 1rem">
        <button type="button" @click="runSampleSim">测试单小时实时决策接口（负电价场景）</button>
        <span v-if="simResult" style="margin-left: 0.75rem">推荐动作：<strong>{{ simResult.action_name }}</strong>（策略：{{ simResult.algorithm }}）</span>
        <span v-if="simError" class="error">{{ simError }}</span>
      </p>
    </div>
  </section>
</template>
