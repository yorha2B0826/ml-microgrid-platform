<script setup lang="ts">
import { reactive, ref } from 'vue'
import { api, type Arrival, type ArrivalResult } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.prediction)
const form = reactive({ arrival: '2021-08-11T10:00', device: 'AC' as Arrival['device'], hours: '', kwh: '' })
const answer = ref<ArrivalResult>()

async function predict() {
  answer.value = await api.predict({
    arrival: form.arrival,
    device: form.device,
    declared_hours: form.hours === '' ? null : Number(form.hours),
    declared_kwh: form.kwh === '' ? null : Number(form.kwh),
  })
}
</script>

<template>
  <header class="page-title">
    <small>监督学习 · 成员 2 & 成员 4</small>
    <h1>短停与充电需求预测</h1>
    <p>TODO (成员 4)：渲染 ROC / PR 曲线、2020 逐月验证折线图、AC/DC 分桩对比表与课程模型对照表。</p>
  </header>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <section class="panel">
    <h2>在线推理表单骨架（POST /api/prediction/session）</h2>
    <form @submit.prevent="predict">
      <div class="pair">
        <label>插枪时间<input v-model="form.arrival" type="datetime-local" required></label>
        <label>电桩类型<select v-model="form.device"><option>AC</option><option>DC</option></select></label>
      </div>
      <div class="pair">
        <label>申报停留 / h<input v-model="form.hours" type="number" step="any" placeholder="未申报"></label>
        <label>申报需求 / kWh<input v-model="form.kwh" type="number" step="any" placeholder="未申报"></label>
      </div>
      <button type="submit">运行预测</button>
    </form>
    <pre v-if="answer" class="scroll">{{ JSON.stringify(answer, null, 2) }}</pre>
    <pre v-if="data" class="scroll">{{ JSON.stringify(data.test, null, 2) }}</pre>
  </section>
</template>
