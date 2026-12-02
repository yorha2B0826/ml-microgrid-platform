<script setup lang="ts">
import { reactive, ref } from "vue";
import { apiClient, type BacktestParams } from "@/api/client";

const form = reactive<BacktestParams>({
  alpha_model: "lightgbm",
  regime_model: "kmeans",
  meta_model: "rf",
  rl_policy: "q_learning",
  top_pct: 0.1,
  prob_threshold: 0.5,
  cost_bps: 15.0,
  drawdown_penalty: 2.0,
  enable_meta_labeling: true,
  panic_position_cap: 0.4,
});

const result = ref<Record<string, unknown> | null>(null);

async function runBacktest() {
  const res = await apiClient.post("/backtest/run", form);
  result.value = res.data;
}
</script>

<template>
  <el-card>
    <template #header>强化学习：动态仓位决策与策略消融对比（Q-Learning vs. SARSA）</template>
    <el-form :inline="true" :model="form">
      <el-form-item label="仓位策略">
        <el-radio-group v-model="form.rl_policy">
          <el-radio-button value="q_learning">Q-Learning</el-radio-button>
          <el-radio-button value="sarsa">SARSA</el-radio-button>
          <el-radio-button value="rule">聚类硬规则</el-radio-button>
          <el-radio-button value="full_invest">纯监督满仓</el-radio-button>
        </el-radio-group>
      </el-form-item>
      <el-form-item label="回撤惩罚 λ">
        <el-input-number v-model="form.drawdown_penalty" :min="0" :max="10" :step="0.5" />
      </el-form-item>
      <el-form-item label="交易费率 (bps)">
        <el-input-number v-model="form.cost_bps" :min="0" :max="50" :step="5" />
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="runBacktest">运行回测</el-button>
      </el-form-item>
    </el-form>
    <p>
      TODO (成员 4): 使用 ECharts 渲染净值/回撤对比曲线、动态仓位面积图、27×4 Q-Table 策略热力图与 Episode 收敛曲线。
    </p>
    <pre v-if="result">{{ JSON.stringify(result, null, 2) }}</pre>
  </el-card>
</template>
