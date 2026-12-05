import { onBeforeUnmount, shallowRef, ref } from "vue";
import { apiClient } from "./client";

export function useResearchQuery<Result>() {
  const result = shallowRef<Result | null>(null);
  const pending = ref(false);
  const error = ref("");
  let active: AbortController | undefined;

  async function load(path: string, params: Record<string, string | number | undefined>) {
    active?.abort();
    const request = new AbortController();
    active = request;
    pending.value = true;
    result.value = null;
    error.value = "";
    try {
      const response = await apiClient.get<Result>(path, { params, signal: request.signal });
      if (active === request) result.value = response.data;
    } catch {
      if (active === request && !request.signal.aborted) error.value = "未能读取结果，请检查服务后重试。";
    } finally {
      if (active === request) pending.value = false;
    }
  }

  onBeforeUnmount(() => active?.abort());
  return { result, pending, error, load };
}
