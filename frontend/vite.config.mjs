import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const distDirectory = fileURLToPath(new URL("./dist", import.meta.url));

export default defineConfig({
  root: distDirectory,
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
