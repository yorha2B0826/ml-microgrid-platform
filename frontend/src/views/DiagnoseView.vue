<script setup lang="ts">
import { ref } from "vue";
import { apiClient } from "@/api/client";

const symbol = ref("sh.600519");
const tradeDate = ref("2026-12-02");
const rlPolicy = ref<"q_learning" | "sarsa">("q_learning");
const result = ref<Record<string, unknown> | null>(null);

async function diagnose() {
  const res = await apiClient.get(`/diagnose/${encodeURIComponent(symbol.value)}`, {
    params: { trade_date: tradeDate.value, rl_policy: rlPolicy.value },
  });
  result.value = res.data;
}
</script>

<template>
  <el-card>
    <template #header>三模型联合实时诊断（无监督状态 → 监督选股/SHAP → 强化学习 Q-Table 仓位）</template>
    <el-form :inline="true">
      <el-form-item label="股票代码">
        <el-input v-model="symbol" placeholder="如 sh.600519" />
      </el-form-item>
      <el-form-item label="交易日期">
        <el-input v-model="tradeDate" placeholder="YYYY-MM-DD" />
      </el-form-item>
      <el-form-item label="RL 策略">
        <el-radio-group v-model="rlPolicy">
          <el-radio-button value="q_learning">Q-Learning</el-radio-button>
          <el-radio-button value="sarsa">SARSA</el-radio-button>
        </el-radio-group>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="diagnose">三模型实时诊断</el-button>
      </el-form-item>
    </el-form>
    <p>
      TODO (成员 4): 展示无监督市场状态、监督 Alpha 分与胜率、ECharts SHAP 归因瀑布图，以及 RL Q-Table 查表仓位建议。
    </p>
    <pre v-if="result">{{ JSON.stringify(result, null, 2) }}</pre>
  </el-card>
</template>
