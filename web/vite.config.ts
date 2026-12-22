import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    // Object form keeps the browser's Host header, which the API's loopback guard checks.
    proxy: { '/models': { target: 'http://127.0.0.1:8765' }, '/runs': { target: 'http://127.0.0.1:8765' } },
  },
})
