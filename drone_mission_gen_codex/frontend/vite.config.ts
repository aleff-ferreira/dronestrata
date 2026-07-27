import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import license from "rollup-plugin-license";

export default defineConfig({
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765"
    }
  },
  build: {
    sourcemap: false,
    rollupOptions: {
      plugins: [
        license({
          thirdParty: {
            includePrivate: false,
            output: {
              file: fileURLToPath(new URL("../web/assets/THIRD-PARTY-NOTICES.txt", import.meta.url)),
              encoding: "utf-8",
              template(dependencies) {
                const header = [
                  "Third-party notices for the dronestrata flight planner bundle.",
                  "This file lists the open-source packages compiled into the planner",
                  "web assets, with their license texts as shipped by their authors.",
                  ""
                ].join("\n");
                const body = dependencies
                  .map((dependency) => {
                    const lines = [
                      "----------------------------------------------------------------------",
                      `${dependency.name} ${dependency.version || ""}`.trim(),
                      `License: ${dependency.license || "unknown"}`
                    ];
                    if (dependency.homepage) lines.push(`Homepage: ${dependency.homepage}`);
                    if (dependency.author && dependency.author.text()) lines.push(`Author: ${dependency.author.text()}`);
                    if (dependency.licenseText) lines.push("", dependency.licenseText.trim());
                    return lines.join("\n");
                  })
                  .join("\n\n");
                return `${header}\n${body}\n`;
              }
            }
          }
        })
      ]
    }
  }
});
