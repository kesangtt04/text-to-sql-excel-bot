import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/ask': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
      '/tables': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
      '/schema': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
      '/teach': {
        target: 'http://127.0.0.1:8001',
        changeOrigin: true,
      },
    },
  },
})
