<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
import { api, num } from './api/client'
import { useResearch } from './api/useResearch'
const { data, error } = useResearch(api.dataset)
</script>

<template>
  <div class="shell">
    <aside class="sidebar">
      <RouterLink class="brand" to="/"><span>⚡</span><div>微电网储能台<small>OPSD DK_1</small></div></RouterLink>
      <nav aria-label="实验模块">
        <RouterLink to="/"><b aria-hidden="true">▦</b>平台总览</RouterLink>
        <RouterLink to="/profiles"><b aria-hidden="true">◈</b>运行态聚类</RouterLink>
        <RouterLink to="/prediction"><b aria-hidden="true">∿</b>电价与负荷预测</RouterLink>
        <RouterLink to="/dispatch"><b aria-hidden="true">⚡</b>储能套利调度</RouterLink>
      </nav>
      <div class="sidebar-note">OPSD 欧洲实测电网<strong>{{ data ? num(data.total_hours, 0) + ' 小时实测' : '加载中…' }}</strong></div>
    </aside>
    <main>
      <header class="topbar"><span>智能微电网 / 风光预测与储能套利</span><span class="status">{{ data ? '数据已就绪' : error || '连接后端…' }}</span></header>
      <div class="content"><RouterView /></div>
      <footer>数据来源：Open Power System Data (DK_1 丹麦西部，CC-BY-4.0)。<a v-if="data" :href="data.source_url" target="_blank" rel="noreferrer">官方数据源</a></footer>
    </main>
  </div>
</template>
