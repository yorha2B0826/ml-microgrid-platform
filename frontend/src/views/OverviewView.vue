<script setup lang="ts">
import { api, num, pct } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.dataset)
const splitNames: Record<string, string> = {
  train: '训练集 (2015–2018)',
  validation: '验证集 (2019)',
  test: '测试集 (2020)',
}
</script>

<template>
  <section class="hero">
    <div>
      <small>OPEN POWER SYSTEM DATA · DK_1 · 项目初始框架</small>
      <h1>智能微电网风光功率预测与储能套利调度平台</h1>
      <p>无监督运行态发现（成员 1）→ 监督多任务电价/净负荷预测（成员 2）→ 强化学习储能套利控制（成员 3）→ 全栈可视化系统（成员 4）。</p>
    </div>
    <span>实测数据<br>2015–2020</span>
  </section>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <template v-if="data">
    <section class="panel">
      <h2>数据集严格时间切分（已接通真实 OPSD DK_1 数据）</h2>
      <p>总计 {{ num(data.total_hours, 0) }} 小时零缺失记录，含 {{ num(data.negative_price_hours, 0) }} 小时真实负电价。TODO (成员 4)：补充顶部 4 项三范式核心 KPI 卡片。</p>
      <div class="scroll">
        <table>
          <thead>
            <tr><th>划分</th><th>起始日</th><th>截止日</th><th>小时数</th><th>负电价小时</th><th>均电价 (EUR/MWh)</th><th>均负荷 (MW)</th><th>新能源占比</th></tr>
          </thead>
          <tbody>
            <tr v-for="(row, name) in data.splits" :key="name">
              <th>{{ splitNames[name] || name }}</th>
              <td>{{ row.start }}</td>
              <td>{{ row.end }}</td>
              <td>{{ num(row.hours, 0) }}</td>
              <td>{{ num(row.negative_price_hours, 0) }}</td>
              <td>{{ num(row.mean_price_eur_mwh, 2) }}</td>
              <td>{{ num(row.mean_load_mw, 1) }}</td>
              <td>{{ pct(row.renewable_share) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </template>
  <p v-else-if="!error" role="status">正在加载 OPSD DK_1 数据集信息…</p>
</template>
