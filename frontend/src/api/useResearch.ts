import { onMounted, shallowRef } from 'vue'

export function useResearch<T>(load: () => Promise<T>) {
  const data = shallowRef<T>()
  const error = shallowRef('')
  onMounted(async () => {
    try {
      data.value = await load()
    } catch (cause) {
      error.value = cause instanceof Error ? cause.message : '加载失败'
    }
  })
  return { data, error }
}
