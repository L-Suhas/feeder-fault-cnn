import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Requests to /api/... are forwarded to the FastAPI backend on port 8000,
// so the React code can simply call fetch('/api/health').
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://localhost:8000' } },
})