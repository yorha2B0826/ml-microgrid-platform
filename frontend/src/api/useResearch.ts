import { onMounted, ref, shallowRef } from 'vue'

export function useResearch<T>(load: () => Promise<T>) {
  const data = shallowRef<T>()
  const error = ref('')
  const loading = ref(false)
  async function reload() {
    // 重试期间不重复请求同一数据源。
    if (loading.value) return
    loading.value = true
    error.value = ''
    data.value = undefined
    try {
      data.value = await load()
    } catch (cause) {
      error.value = cause instanceof Error ? cause.message : '加载失败'
    } finally {
      loading.value = false
    }
  }
  onMounted(reload)
  return { data, error, loading, reload }
}
