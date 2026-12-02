<script setup lang="ts">
import { ref } from "vue";
import { apiClient } from "@/api/client";

const symbol = ref("600519.SH");
const tradeDate = ref("2025-12-01");
const result = ref<Record<string, unknown> | null>(null);

async function diagnose() {
  const res = await apiClient.get(`/diagnose/${encodeURIComponent(symbol.value)}`, {
    params: { trade_date: tradeDate.value },
  });
  result.value = res.data;
}
</script>

<template>
  <el-card>
    <template #header>单股信号诊断页（三模型实时推理 + SHAP 归因）</template>
    <el-form :inline="true">
      <el-form-item label="股票代码">
        <el-input v-model="symbol" placeholder="如 600519.SH" />
      </el-form-item>
      <el-form-item label="交易日期">
        <el-input v-model="tradeDate" placeholder="YYYY-MM-DD" />
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="diagnose">诊断信号</el-button>
      </el-form-item>
    </el-form>
    <p>TODO (成员 D): 展示当前市场状态、Alpha 排名分、止盈胜率与 ECharts SHAP 瀑布图。</p>
    <pre v-if="result">{{ JSON.stringify(result, null, 2) }}</pre>
  </el-card>
</template>
