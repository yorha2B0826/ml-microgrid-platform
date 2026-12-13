<script setup lang="ts">
defineProps<{ mock?: boolean; real: string; example: string }>()
</script>
<template>
  <span class="source-badge" :class="{ mock }">{{
    mock === true ? example : mock === false ? real : '来源未就绪'
  }}</span>
</template>
