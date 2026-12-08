import { defineConfig } from 'vite';

// dev: `npm run server` (API on 8787) + `npm run dev` (Vite proxies /api and /admin to it)
export default defineConfig({
  server: { proxy: { '/api': 'http://localhost:8787', '/admin': 'http://localhost:8787' } },
  build: { outDir: 'dist', assetsInlineLimit: 0 },
});
