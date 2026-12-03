import { spawn, execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const vizRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(vizRoot, "..");
const outDir = path.join(repoRoot, "results", "figures");
fs.mkdirSync(outDir, { recursive: true });

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].filter(Boolean);

function findChrome() {
  for (const candidate of CHROME_CANDIDATES) {
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new Error(
    "No Chromium/Chrome binary found. Set CHROME_PATH env var and re-run `npm run export`."
  );
}

async function waitForServer(url, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`Timed out waiting for Vite preview server at ${url}`);
}

const TARGETS = [
  {
    query: "fig1",
    width: 1400,
    height: 820,
    file: "fig1_ablation_ladder.png",
  },
  {
    query: "fig2",
    width: 1400,
    height: 815,
    file: "fig2_training_curves.png",
  },
  {
    query: "fig3",
    width: 1400,
    height: 800,
    file: "fig3_architecture_and_loops.png",
  },
  {
    query: "social",
    width: 1280,
    height: 640,
    file: "social_preview.png",
  },
];

const PORT = 4173;
const BASE_URL = `http://127.0.0.1:${PORT}`;
const chromePath = findChrome();
const viteBin = path.join(vizRoot, "node_modules", "vite", "bin", "vite.js");

if (!fs.existsSync(path.join(vizRoot, "dist", "index.html"))) {
  throw new Error("Missing viz/dist. Run `npm run build` before `npm run export`.");
}

const server = spawn(process.execPath, [viteBin, "preview", "--host", "127.0.0.1", "--port", String(PORT), "--strictPort"], {
  cwd: vizRoot,
  stdio: "ignore",
});

try {
  await waitForServer(BASE_URL);
  console.log(`[export] Vite preview ready at ${BASE_URL} | Chrome: ${chromePath}`);

  for (const target of TARGETS) {
    const outPath = path.join(outDir, target.file);
    const url = `${BASE_URL}/?export=${target.query}`;
    const args = [
      "--headless=new",
      "--disable-gpu",
      "--no-sandbox",
      "--hide-scrollbars",
      "--force-device-scale-factor=2",
      `--window-size=${target.width},${target.height}`,
      "--virtual-time-budget=4000",
      `--screenshot=${outPath}`,
      url,
    ];
    execFileSync(chromePath, args, { stdio: "pipe" });
    const sizeKb = (fs.statSync(outPath).size / 1024).toFixed(1);
    console.log(`[export] Wrote ${target.file} (${target.width}x${target.height} @2x, ${sizeKb} KB)`);
  }
} finally {
  server.kill();
}
