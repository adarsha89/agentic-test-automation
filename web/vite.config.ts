import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/api': 'http://localhost:8080', '/config.json': 'http://localhost:8080' } },
  test: { include: ['src/**/*.test.tsx'], environment: 'jsdom', globals: true, setupFiles: './src/test-setup.ts' },
});
