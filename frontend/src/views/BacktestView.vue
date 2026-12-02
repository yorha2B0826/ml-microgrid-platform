<script setup lang="ts">
import { reactive, ref } from "vue";
import { apiClient, type BacktestParams } from "@/api/client";

const form = reactive<BacktestParams>({
  alpha_model: "lightgbm",
  regime_model: "gmm",
  meta_model: "rf",
  top_pct: 0.1,
  take_profit_k: 2.0,
  stop_loss_k: 1.5,
  max_holding_days: 10,
  prob_threshold: 0.55,
  cost_bps: 15.0,
  enable_regime_control: true,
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
    <template #header>策略回测与风控对比页（Meta-Labeling + 聚类仓位风控）</template>
    <el-form :inline="true" :model="form">
      <el-form-item label="聚类仓位风控">
        <el-switch v-model="form.enable_regime_control" />
      </el-form-item>
      <el-form-item label="Meta-Labeling 过滤">
        <el-switch v-model="form.enable_meta_labeling" />
      </el-form-item>
      <el-form-item label="止盈阈值 p">
        <el-input-number v-model="form.prob_threshold" :min="0" :max="0.95" :step="0.05" />
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="runBacktest">运行回测</el-button>
      </el-form-item>
    </el-form>
    <p>TODO (成员 D): 补全止盈/止损倍数与费率滑块，并用 ECharts 渲染策略净值、基准净值、超额收益与回撤对比。</p>
    <pre v-if="result">{{ JSON.stringify(result, null, 2) }}</pre>
  </el-card>
</template>
