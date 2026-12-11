<script setup lang="ts">
import { api, num } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.prediction)
</script>

<template>
  <section class="panel">
    <h2>成员 2：监督学习（高电价预警与次小时电价/净负荷预测）</h2>
    <p v-if="data?.is_mock">当前展示为 Mock 占位数据，待成员 2 运行 <code>make train-supervised</code> 产出真实 <code>prediction.json</code> 后自动切换。TODO (成员 4)：补充 ROC/PR 曲线与典型周真实 vs 预测电价折线图。</p>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <div v-if="data" class="scroll">
      <h3>高电价尖峰预警（二分类对比）</h3>
      <table>
        <thead><tr><th>模型</th><th>VAL AUC</th><th>VAL AP</th><th>VAL F1</th><th>TEST AUC</th><th>TEST AP</th><th>TEST F1</th><th>TEST Brier</th></tr></thead>
        <tbody>
          <tr v-for="m in data.high_price_classification.models" :key="m.model">
            <th>{{ m.model }}</th>
            <td>{{ num(m.val_auc, 4) }}</td><td>{{ num(m.val_ap, 4) }}</td><td>{{ num(m.val_f1, 4) }}</td>
            <td>{{ num(m.test_auc, 4) }}</td><td>{{ num(m.test_ap, 4) }}</td><td>{{ num(m.test_f1, 4) }}</td><td>{{ num(m.test_brier, 4) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
