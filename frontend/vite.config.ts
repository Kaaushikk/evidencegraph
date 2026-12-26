import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiProxy = {
  "/api": {
    target: process.env.EG_API_URL || "http://127.0.0.1:8013",
    rewrite: (path: string) => path.replace(/^\/api/, ""),
  },
};

export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: Number(process.env.EG_WEB_PORT || 5173), strictPort: true, proxy: apiProxy },
  preview: { host: "127.0.0.1", port: Number(process.env.EG_WEB_PORT || 4173), strictPort: true, proxy: apiProxy },
});
