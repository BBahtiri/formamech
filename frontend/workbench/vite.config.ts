import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The production build lands next to the other bundled UI assets and is served
// by `formamech workbench`. In development, `npm run dev` proxies /api to a
// running `formamech workbench --no-auth --no-open`.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../../src/formamech/_workbench_assets",
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 900,
  },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/__tests__/setup.ts"],
  },
});
