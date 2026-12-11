<script setup lang="ts">
import { ref } from 'vue'
import { api, type Replay } from '../api/client'
import { useResearch } from '../api/useResearch'

const { data, error } = useResearch(api.dispatch)
const strategy = ref('Q-learning')
const replay = ref<Replay>()

async function runReplay(start: string) {
  replay.value = await api.replay(start, strategy.value)
}
</script>

<template>
  <header class="page-title">
    <small>强化学习 · 成员 3 & 成员 4</small>
    <h1>站点充电调度回测</h1>
    <p>TODO (成员 4)：渲染测试周 15 分钟功率对比曲线、SARSA/Q-learning 验证收敛曲线与全策略对照表。</p>
  </header>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <section v-else-if="data" class="panel">
    <h2>接口预览（/api/dispatch/report &amp; /replay）</h2>
    <div class="pair controls">
      <label>策略<select v-model="strategy"><option v-for="(_, name) in data.strategies" :key="name">{{ name }}</option></select></label>
      <button type="button" @click="runReplay(data.strategies.FIFO.episodes[0].start)">试跑首周回放</button>
    </div>
    <pre v-if="replay" class="scroll">{{ JSON.stringify(replay, null, 2) }}</pre>
    <pre class="scroll">{{ JSON.stringify(data.recommended) }} / 窗口数: {{ data.counts.test.episodes }}</pre>
  </section>
  <p v-else role="status">正在加载调度接口…</p>
</template>
