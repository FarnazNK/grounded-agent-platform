import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      "^/api/workspace/(auth/(login|me)|workspaces|documents(?:/[^?]*)?|ingestions/[^?]+|query)(?:\\?|$)": {
        target: process.env.WORKSPACE_API_TARGET || process.env.DEMO_API_TARGET || "https://grounded-agent-api.vercel.app",
        changeOrigin: true,
        rewrite: path => path.replace(/^\/api\/workspace\//, "/v1/"),
      },
      "/api/demo/": {
        target: process.env.DEMO_API_TARGET || "https://grounded-agent-api.vercel.app",
        changeOrigin: true,
        rewrite: path => path.replace(/^\/api\/demo\//, "/v1/demo/"),
      },
    },
  },
});
