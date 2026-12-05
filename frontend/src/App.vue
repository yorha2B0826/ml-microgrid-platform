<script setup lang="ts">
const navigation = [
  { path: "/regime", label: "市场状态", icon: "M3 13h4l3-8 4 14 3-6h4" },
  { path: "/factors", label: "因子分析", icon: "M4 19h16M7 15v-4m5 4V5m5 10V8" },
  { path: "/backtest", label: "策略回测", icon: "m4 16 5-6 4 4 7-8m-5 0h5v5" },
  { path: "/diagnose", label: "单股诊断", icon: "m19 19-4-4m2-5a6 6 0 1 1-12 0 6 6 0 0 1 12 0Z" },
];
</script>

<template>
  <div class="platform">
    <aside class="rail">
      <RouterLink class="brand" to="/" aria-label="量化投研平台首页">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 28 28" fill="none"><path d="M5 19l6-8 5 4 7-9M17 6h6v6" /></svg>
        </span>
        <span><strong>量化投研平台</strong><small>ML Quant Platform</small></span>
      </RouterLink>
      <nav class="nav" aria-label="平台导航">
        <RouterLink v-for="item in navigation" :key="item.path" :to="item.path">
          <svg viewBox="0 0 24 24" aria-hidden="true" fill="none"><path :d="item.icon" /></svg>
          {{ item.label }}
        </RouterLink>
      </nav>
      <div class="rail-footer">机器学习课程项目</div>
    </aside>
    <main class="workspace">
      <header class="workspace-bar"><span>投研工作台</span><span>课程演示</span></header>
      <div class="workspace-content"><RouterView /></div>
    </main>
  </div>
</template>

<style>
:root {
  color-scheme: light;
  --canvas: #f2f6fc;
  --paper: #fff;
  --ink: #152744;
  --secondary: #536783;
  --border: #d8e3f2;
  --blue: #245fe5;
  --blue-soft: #eaf1ff;
  --el-color-primary: var(--blue);
  color: var(--ink);
  background: var(--canvas);
  font-family: "Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif;
  line-height: 1.5;
  font-synthesis: none;
}
* { box-sizing: border-box; }
body { margin: 0; }
button, input, select { font: inherit; }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible {
  outline: 2px solid var(--blue); outline-offset: 3px;
}
.platform { display: grid; grid-template-columns: 216px minmax(0, 1fr); min-height: 100vh; }
.rail { display: flex; flex-direction: column; background: var(--paper); border-right: 1px solid var(--border); }
.brand { display: flex; align-items: center; gap: 10px; padding: 20px 16px; text-decoration: none; color: var(--ink); }
.brand-mark { width: 36px; height: 36px; display: grid; place-items: center; flex: none; background: var(--blue); border-radius: 8px; color: white; }
.brand-mark svg { width: 24px; stroke: currentColor; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
.brand strong, .brand small { display: block; }
.brand strong { font-weight: 750; font-size: 15px; }
.brand small { color: var(--secondary); font-size: 11px; }
.nav { padding: 12px; display: grid; gap: 5px; }
.nav a { display: flex; align-items: center; gap: 9px; padding: 10px 12px; color: var(--secondary); border: 1px solid transparent; border-radius: 7px; text-decoration: none; font-size: 14px; white-space: nowrap; }
.nav a:hover { background: var(--canvas); color: var(--ink); }
.nav .router-link-active { background: var(--blue-soft); color: #184cbd; border-color: #d5e3ff; font-weight: 700; }
.nav svg { width: 18px; height: 18px; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; flex: none; }
.rail-footer { margin-top: auto; padding: 20px 18px; color: var(--secondary); font-size: 12px; }
.workspace-bar { height: 54px; padding: 0 clamp(16px, 3vw, 38px); display: flex; align-items: center; justify-content: space-between; background: var(--paper); border-bottom: 1px solid var(--border); color: var(--secondary); font-size: 13px; }
.workspace-bar span:first-child { color: var(--ink); font-weight: 650; }
.workspace-content { max-width: 1500px; margin: 0 auto; padding: 26px clamp(16px, 3vw, 38px) 48px; }
.research { display: grid; gap: 16px; }
.research-head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 10px; }
.research-head h1 { margin: 0; font-size: clamp(24px, 3vw, 32px); letter-spacing: -.04em; }
.research-head p, .research-panel p { margin: 4px 0 0; color: var(--secondary); font-size: 13px; }
.demo-badge { display: inline-block; color: #184cbd; background: var(--blue-soft); border: 1px solid #d5e3ff; border-radius: 6px; padding: 4px 9px; font-size: 12px; white-space: nowrap; }
.research-filters { display: flex; align-items: flex-end; flex-wrap: wrap; gap: 10px 16px; }
.research-filters label { display: grid; gap: 4px; color: var(--secondary); font-size: 12px; }
.research-filters :is(select, input, button), .research-state button { color: var(--ink); background: var(--paper); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; min-height: 37px; }
.research-filters button, .research-state button { color: #fff; background: var(--blue); border-color: var(--blue); cursor: pointer; }
.research-filters button:disabled { opacity: .65; cursor: wait; }
.research-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.research-panel, .research-stats, .research-state { background: var(--paper); border: 1px solid var(--border); border-radius: 10px; padding: 16px; min-width: 0; }
.research-panel h2 { margin: 0; font-size: 16px; }
.research-stats { margin: 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 12px 16px; }
.research-stats dt { font-size: 12px; color: var(--secondary); }
.research-stats dd { margin: 3px 0 0; font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.research-state { color: var(--secondary); font-size: 14px; }
.research-state button { margin-inline-start: 8px; }
@media (max-width: 900px) { .research-grid { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 760px) {
  .platform { grid-template-columns: minmax(0, 1fr); align-content: start; }
  .rail { border-right: 0; border-bottom: 1px solid var(--border); }
  .brand { padding: 12px 16px 6px; }
  .nav { grid-template-columns: repeat(4, minmax(0, 1fr)); padding: 8px; gap: 2px; }
  .nav a { justify-content: center; padding: 8px 2px; font-size: 12px; gap: 3px; }
  .nav svg { width: 14px; height: 14px; }
  .workspace-bar, .rail-footer { display: none; }
}
</style>
