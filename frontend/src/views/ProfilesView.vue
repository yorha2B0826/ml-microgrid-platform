<script setup lang="ts">
import { ref } from 'vue'
import { api } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.profiles)
const mode = ref<'kmeans' | 'dbscan'>('kmeans')
</script>

<template>
  <header class="page-title">
    <small>无监督学习 · 成员 1 & 成员 4</small>
    <h1>充电会话画像</h1>
    <p>TODO (成员 4)：基于 ResearchChart (ECharts) 渲染 PCA 二维散点图、K-Means/DBSCAN 指标卡片与验证参数扫表。</p>
  </header>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <section v-else-if="data" class="panel">
    <div class="panel-header">
      <h2>接口预览（/api/profiles/report）</h2>
      <label>算法<select v-model="mode"><option value="kmeans">K-Means</option><option value="dbscan">DBSCAN</option></select></label>
    </div>
    <pre class="scroll">{{ JSON.stringify(data[mode], null, 2) }}</pre>
  </section>
  <p v-else role="status">正在加载画像接口…</p>
</template>
