<script setup lang="ts">
import { onMounted, ref } from "vue";
import { apiClient } from "@/api/client";

const model = ref<"lightgbm" | "ridge" | "elasticnet">("lightgbm");
const data = ref<Record<string, unknown> | null>(null);

async function loadFactors() {
  const res = await apiClient.get("/factors/analysis", { params: { model: model.value } });
  data.value = res.data;
}

onMounted(loadFactors);
</script>

<template>
  <el-card>
    <template #header>
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <span>多因子投研页（回归 Cross-Sectional Alpha）</span>
        <el-radio-group v-model="model" size="small" @change="loadFactors">
          <el-radio-button value="lightgbm">LightGBM</el-radio-button>
          <el-radio-button value="ridge">Ridge</el-radio-button>
          <el-radio-button value="elasticnet">ElasticNet</el-radio-button>
        </el-radio-group>
      </div>
    </template>
    <p>TODO (成员 D): 使用 Apache ECharts 渲染 IC 时序柱状图、五分组多空净值曲线与 Top 特征重要性。</p>
    <pre v-if="data">{{ JSON.stringify(data, null, 2) }}</pre>
  </el-card>
</template>
