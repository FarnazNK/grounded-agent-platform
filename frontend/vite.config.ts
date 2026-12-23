import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      "/api/demo/": {
        target: process.env.DEMO_API_TARGET || "https://grounded-agent-api.vercel.app",
        changeOrigin: true,
        rewrite: path => path.replace(/^\/api\/demo\//, "/v1/demo/"),
      },
    },
  },
});
