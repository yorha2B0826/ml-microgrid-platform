<script setup lang="ts">
import { api, num, pct } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.profiles)
</script>

<template>
  <section class="panel">
    <h2>成员 1：无监督学习（电网日负荷运行态发现）</h2>
    <p v-if="data?.is_mock">当前展示为 Mock 占位数据，待成员 1 运行 <code>make train-profiles</code> 产出真实 <code>profiles.json</code> 后自动切换。TODO (成员 4)：补充 PCA 二维散点图与 K/DBSCAN 调参曲线。</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div v-if="data" class="scroll">
      <table>
        <thead><tr><th>簇名称</th><th>测试集天数</th><th>周末占比</th><th>均负荷 (MW)</th><th>均新能源 (MW)</th><th>均电价 (€)</th><th>日内价差 (€)</th></tr></thead>
        <tbody>
          <tr v-for="c in data.cluster_profiles_test" :key="c.cluster_id">
            <th>{{ c.name }}</th>
            <td>{{ c.test_days }}</td>
            <td>{{ pct(c.weekend_share) }}</td>
            <td>{{ num(c.mean_load_mw, 1) }}</td>
            <td>{{ num(c.mean_renewable_mw, 1) }}</td>
            <td>{{ num(c.mean_price_eur_mwh, 2) }}</td>
            <td>{{ num(c.daily_price_spread_eur_mwh, 2) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
