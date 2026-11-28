import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The backend (`uv run patienos`) serves the built app at /app and the API on the
// same port. In development, Vite forwards the API and WebRTC calls to it.
const backend = "http://localhost:7860";

export default defineConfig({
  base: "/app/",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": backend,
      "/start": backend,
      "/sessions": backend,
      "/debrief": backend,
    },
  },
});
