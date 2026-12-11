<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
import { api, num } from './api/client'
import { useResearch } from './api/useResearch'
const { data, error } = useResearch(api.dataset)
</script>

<template>
  <div class="shell">
    <aside class="sidebar">
      <RouterLink class="brand" to="/"><span>ϟ</span><div>园区充电台<small>ACN RESEARCH</small></div></RouterLink>
      <nav aria-label="实验模块">
        <RouterLink to="/"><b aria-hidden="true">▦</b>实验总览</RouterLink>
        <RouterLink to="/profiles"><b aria-hidden="true">◈</b>会话画像</RouterLink>
        <RouterLink to="/prediction"><b aria-hidden="true">∿</b>需求预测</RouterLink>
        <RouterLink to="/dispatch"><b aria-hidden="true">ϟ</b>调度回测</RouterLink>
      </nav>
      <div class="sidebar-note">CALTECH ACN-DATA<strong>{{ data ? num(data.raw, 0) + ' 条实测会话' : '会话数据' }}</strong></div>
    </aside>
    <main>
      <header class="topbar"><span>能源管理 / 充电调度</span><span class="status">{{ data ? '模型已加载' : error || '连接模型…' }}</span></header>
      <div class="content"><RouterView /></div>
      <footer>充电会话来自实测。调度结果基于历史回放。<a v-if="data" :href="data.source">数据快照</a></footer>
    </main>
  </div>
</template>
