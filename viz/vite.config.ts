import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: { port: 4173, fs: { allow: [".."] } },
  preview: { port: 4173 },
});
