<template>
  <el-container class="layout-root">
    <el-aside width="240px" class="sidebar">
      <div class="brand">Regime-Aware Quant</div>
      <el-menu
        :default-active="$route.path"
        router
        background-color="#0f172a"
        text-color="#cbd5e1"
        active-text-color="#38bdf8"
      >
        <el-menu-item index="/regime">1. 无监督：市场状态看板</el-menu-item>
        <el-menu-item index="/factors">2. 监督：多因子与信号评估</el-menu-item>
        <el-menu-item index="/backtest">3. 强化学习：动态仓位与回测</el-menu-item>
        <el-menu-item index="/diagnose">4. 三模型联动诊断 (SHAP)</el-menu-item>
      </el-menu>
    </el-aside>
    <el-main class="main-content">
      <router-view />
    </el-main>
  </el-container>
</template>

<style scoped>
.layout-root {
  min-height: 100vh;
}
.sidebar {
  background: #0f172a;
  color: #f8fafc;
}
.brand {
  padding: 20px 16px;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.4px;
  border-bottom: 1px solid #1e293b;
}
.main-content {
  background: #f8fafc;
  padding: 24px;
}
</style>
