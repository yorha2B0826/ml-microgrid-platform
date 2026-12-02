<script setup lang="ts">
import { onMounted, ref } from "vue";
import { apiClient } from "@/api/client";

const method = ref<"kmeans" | "hierarchical" | "dbscan" | "gmm">("kmeans");
const data = ref<Record<string, unknown> | null>(null);

async function loadOverview() {
  const res = await apiClient.get("/regime/overview", { params: { method: method.value } });
  data.value = res.data;
}

onMounted(loadOverview);
</script>

<template>
  <el-card>
    <template #header>
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <span>无监督学习：市场状态看板（PCA 降维 + 聚类）</span>
        <el-radio-group v-model="method" size="small" @change="loadOverview">
          <el-radio-button value="kmeans">K-Means</el-radio-button>
          <el-radio-button value="hierarchical">层次聚类</el-radio-button>
          <el-radio-button value="dbscan">DBSCAN</el-radio-button>
          <el-radio-button value="gmm">GMM</el-radio-button>
        </el-radio-group>
      </div>
    </template>
    <p>
      TODO (成员 4): 使用 Apache ECharts 渲染指数 K 线叠加状态色块 + PCA 二维散点图 + SSE 肘部曲线 & 轮廓系数。
    </p>
    <pre v-if="data">{{ JSON.stringify(data, null, 2) }}</pre>
  </el-card>
</template>
