import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5174,
    strictPort: true,
    proxy: { '/api': 'http://127.0.0.1:8002' },
  },
  build: {
    rollupOptions: { output: { manualChunks(id) {
      if (id.includes('/node_modules/zrender/')) return 'chart-renderer'
      if (id.includes('/node_modules/echarts/')) return 'charts'
    } } },
  },
})
