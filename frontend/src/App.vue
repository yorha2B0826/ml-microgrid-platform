<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
// 导航沿用已有路由，图形只作辅助，不替代中文标签。
const links = [
  ['/', '总览', 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z'],
  ['/profiles', '运行态', 'M3 17l5-8 5 5 7-10 M3 21h18'],
  ['/prediction', '预测', 'M3 18l6-7 4 3 8-10 M16 4h5v5'],
  ['/dispatch', '调度', 'M3 7h7m4 0h7M3 17h11m4 0h3 M10 4v6m5 4v6'],
] as const
</script>
<template>
  <header class="mast"><div class="mast-inner">
    <RouterLink class="brand" to="/"><svg aria-hidden="true" viewBox="0 0 36 36"><rect width="36" height="36" rx="11" fill="#087cb9"/><path d="m5 22 7-1 4-12 3 18 4-12 3 4h5" fill="none" stroke="white" stroke-width="2.4" stroke-linejoin="round"/></svg>微电网决策台</RouterLink>
    <nav aria-label="研究模块"><RouterLink v-for="[to, name, icon] in links" :key="to" :to="to"><svg viewBox="0 0 24 24" aria-hidden="true"><path :d="icon"/></svg>{{ name }}</RouterLink></nav>
    <span class="region">丹麦西部 <b>DK_1</b></span>
  </div></header>
  <main class="content"><RouterView /></main>
</template>
