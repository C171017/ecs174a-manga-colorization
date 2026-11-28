import { spawn } from "node:child_process";
import { resolve } from "node:path";
import vinext from "vinext";
import { defineConfig, type ViteDevServer } from "vite";
import hostingConfig from "./.openai/hosting.json";
import { readExecutionProfile } from "./scripts/execution-profile.mjs";
import { configureToolEnvironment } from "./scripts/tool-environment.mjs";
import { sites } from "./scripts/vite/sites-vite-plugin";
import { connectorPreview } from "./scripts/vite/connector-preview-plugin.mjs";

const SITE_CREATOR_PLACEHOLDER_DATABASE_ID =
  "00000000-0000-4000-8000-000000000000";

const { d1, r2 } = hostingConfig;
const workersBuild = process.env.MANGA_LAB_WORKERS;
const productionBindings = {
  name: "ecs174-manga-lab",
  compatibility_date: "2026-05-15",
  workers_dev: workersBuild === "staging",
  preview_urls: false,
  ...(workersBuild === "production" ? {
    routes: [{ pattern: "ecs174.c171017.com", custom_domain: true }],
  } : {}),
  vars: { MANGA_LAB_PUBLIC: "1" },
  d1_databases: [{
    binding: "DB",
    database_name: "ecs174-manga-lab",
    database_id: "1defbf67-b5ee-4323-bbda-ace8090cce59",
  }],
  r2_buckets: [],
};

// macOS Seatbelt blocks FSEvents, so Codex previews need polling for HMR.
const isCodexSeatbeltSandbox = process.env.CODEX_SANDBOX === "seatbelt";
const managedLinux = readExecutionProfile() === "managed-linux";

const localBindingConfig = {
  main: "./worker/index.ts",
  compatibility_flags: ["nodejs_compat"],
  d1_databases: d1
    ? [
        {
          binding: d1,
          database_name: "site-creator-d1",
          database_id: SITE_CREATOR_PLACEHOLDER_DATABASE_ID,
        },
      ]
    : [],
  r2_buckets: r2
    ? [
        {
          binding: r2,
          bucket_name: "site-creator-r2",
        },
      ]
    : [],
};

export default defineConfig(async ({ command }) => {
  configureToolEnvironment(process.cwd());

  // Wrangler snapshots its log path while the Cloudflare plugin is imported.
  const { cloudflare } = await import("@cloudflare/vite-plugin");

  return {
    server: {
      fs: { deny: [".env", ".env.*", "*.{crt,pem}", "**/.git/**", "**/.training-state/**", "**/*.pt", "**/*.parquet"] },
      // Explicit localhost-only inference companion; absent from production builds.
      proxy: { "/__layers": { target: "http://127.0.0.1:8766", changeOrigin: true, rewrite: (path: string) => path.replace(/^\/__layers/, "") } },
      ...(managedLinux
        ? { host: "0.0.0.0", allowedHosts: ["terminal.local"] }
        : {}),
      ...(isCodexSeatbeltSandbox
        ? { watch: { useFsEvents: false, usePolling: true } }
        : {}),
    },
    plugins: [
      {
        name: "manga-visual-quality",
        configureServer(server: ViteDevServer) {
          const host = server.httpServer;
          if (!host || managedLinux || process.env.MANGA_VISUAL_REVIEW === "off") return;
          let reviewer: ReturnType<typeof spawn> | undefined;
          host.once("listening", () => {
            const addr = host.address();
            if (!addr || typeof addr === "string" || !["127.0.0.1", "::1"].includes(addr.address)) return;
            const url = "http://" + (addr.address === "::1" ? "[::1]" : addr.address) + ":" + addr.port;
            reviewer = spawn(process.execPath, ["--experimental-strip-types", resolve(server.config.root, "scripts/review-models.mjs"), url],
              {stdio: ["ignore", "inherit", "inherit"]});
          });
          host.once("close", () => reviewer?.kill());
        },
      },
      vinext(),
      sites({ mockAuth: !managedLinux }),
      connectorPreview(),
      cloudflare({
        viteEnvironment: { name: "rsc", childEnvironments: ["ssr"] },
        inspectorPort: false,
        config: {
          ...localBindingConfig,
          ...(workersBuild ? productionBindings : {}),
          ...(command === "serve"
            ? {
                services: [
                  {
                    binding: "CONNECTORS",
                    service: "sites-connector-preview",
                    entrypoint: "ConnectorPreview",
                  },
                ],
              }
            : {}),
        },
        ...(command === "serve"
          ? {
              auxiliaryWorkers: [
                {
                  config: {
                    name: "sites-connector-preview",
                    main: "./scripts/connector-preview/worker.mjs",
                    compatibility_date: "2026-05-15",
                  },
                },
              ],
            }
          : {}),
      }),
    ],
  };
});
