import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Builds the viewer into ../viewer (served by scripts/serve.py). The assets in ../viewer/assets are produced by
// scripts/build_assets.py and are not touched: emptyOutDir is off and the bundle goes to ../viewer/build.
export default defineConfig({
  plugins: [react()],
  base: './',
  publicDir: false,
  build: { outDir: '../viewer', emptyOutDir: false, assetsDir: 'build', chunkSizeWarningLimit: 3000 },
});
