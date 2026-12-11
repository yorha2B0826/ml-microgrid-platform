<script setup lang="ts">
import { api, num } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.dataset)
const splitNames: Record<string, string> = { train: '训练 (2019)', validation: '验证 (2020)', test: '测试 (2021)' }
</script>

<template>
  <section class="hero">
    <div>
      <small>CALTECH ACN-DATA · 项目框架</small>
      <h1>园区电动车充电需求预测与调度平台</h1>
      <p>无监督会话画像 → 监督到站预测 → 强化学习约束调度（待各模块联调接入）。</p>
    </div>
    <span>实测数据<br>2019–2021</span>
  </section>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <template v-if="data">
    <section class="panel">
      <h2>数据集时间划分（已接通真实数据）</h2>
      <p>TODO (成员 4)：补充顶部 4 项核心 KPI 卡片与模块跳转入口。</p>
      <div class="scroll">
        <table>
          <thead><tr><th>划分</th><th>起始日</th><th>截止日（不含）</th><th>会话数</th><th>直流快充</th><th>已申报停留</th></tr></thead>
          <tbody>
            <tr v-for="(row, name) in data.splits" :key="name">
              <th>{{ splitNames[name] || name }}</th>
              <td>{{ row.start }}</td><td>{{ row.end_exclusive }}</td>
              <td>{{ num(row.sessions, 0) }}</td><td>{{ num(row.fast, 0) }}</td><td>{{ num(row.declared, 0) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </template>
  <p v-else-if="!error" role="status">正在加载数据集信息…</p>
</template>
