<script setup lang="ts">
defineProps<{ error: string; loading: boolean }>()
defineEmits<{ retry: [] }>()
</script>
<template>
  <div v-if="error" class="error">
    <span role="alert">{{ error }}</span> <button type="button" @click="$emit('retry')">重试</button>
  </div>
  <p v-else-if="loading" class="empty" role="status">正在读取数据…</p>
</template>
