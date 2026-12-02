<script setup lang="ts">
import { onMounted, ref } from "vue";
import { apiClient } from "@/api/client";

const model = ref<"lightgbm" | "gbdt" | "ridge" | "elasticnet">("lightgbm");
const metaModel = ref<"rf" | "lr" | "svm">("rf");
const data = ref<Record<string, unknown> | null>(null);

async function loadFactors() {
  const res = await apiClient.get("/factors/analysis", {
    params: { model: model.value, meta_model: metaModel.value },
  });
  data.value = res.data;
}

onMounted(loadFactors);
</script>

<template>
  <el-card>
    <template #header>
      <div style="display: flex; justify-content: space-between; align-items: center; gap: 12px;">
        <span>监督学习：多因子选股回归与信号校准评估</span>
        <div style="display: flex; gap: 10px;">
          <el-radio-group v-model="model" size="small" @change="loadFactors">
            <el-radio-button value="lightgbm">LightGBM</el-radio-button>
            <el-radio-button value="gbdt">GBDT</el-radio-button>
            <el-radio-button value="ridge">Ridge</el-radio-button>
            <el-radio-button value="elasticnet">ElasticNet</el-radio-button>
          </el-radio-group>
          <el-radio-group v-model="metaModel" size="small" @change="loadFactors">
            <el-radio-button value="rf">RF</el-radio-button>
            <el-radio-button value="lr">LR</el-radio-button>
            <el-radio-button value="svm">SVM</el-radio-button>
          </el-radio-group>
        </div>
      </div>
    </template>
    <p>
      TODO (成员 4): 使用 ECharts 渲染 IC 时序柱状图、五分组多空净值曲线、置换特征重要性与概率校准曲线 (Brier Score)。
    </p>
    <pre v-if="data">{{ JSON.stringify(data, null, 2) }}</pre>
  </el-card>
</template>
