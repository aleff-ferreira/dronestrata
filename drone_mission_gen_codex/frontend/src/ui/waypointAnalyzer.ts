import type { CompatibilityProfile, PlaceholderReport, WaypointDirectoryReport } from "../core/models";
import { readFileAsDataUrl } from "../storage";

interface AnalyzerFile {
  file: File;
  path: string;
}

export interface WaypointAnalyzerHost {
  onAnalyzed(report: WaypointDirectoryReport, profile: CompatibilityProfile | null, placeholder: PlaceholderReport | null): void;
}

type AnalyzerState = "idle" | "analyzing" | "success" | "error";

const STEP_LABELS = [
  "Choose the waypoint folder or a zip copy",
  "Scan capability JSON and saved missions",
  "Inspect KMZ structure and WPML fields",
  "Derive controller limits and action support",
  "Verify the local profile evidence"
];

export class WaypointAnalyzer {
  private host: WaypointAnalyzerHost;
  private overlay: HTMLDivElement | null = null;
  private state: AnalyzerState = "idle";
  private report: WaypointDirectoryReport | null = null;
  private error = "";
  private fileLabel = "";
  private tutorialQuery = "";
  private escHandler = (e: KeyboardEvent) => { if (e.key === "Escape" && this.state !== "analyzing") this.close(); };

  constructor(host: WaypointAnalyzerHost) {
    this.host = host;
  }

  open(): void {
    if (this.overlay) return;
    this.state = "idle";
    this.report = null;
    this.error = "";
    this.fileLabel = "";
    const overlay = document.createElement("div");
    overlay.className = "modalOverlay";
    overlay.id = "waypointAnalyzerOverlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-labelledby", "waypointAnalyzerTitle");
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay && this.state !== "analyzing") this.close();
    });
    document.body.appendChild(overlay);
    document.addEventListener("keydown", this.escHandler);
    this.overlay = overlay;
    this.render();
  }

  close(): void {
    if (!this.overlay) return;
    document.removeEventListener("keydown", this.escHandler);
    this.overlay.remove();
    this.overlay = null;
  }

  private render(): void {
    if (!this.overlay) return;
    this.overlay.innerHTML = `
      <div class="modalCard wizardCard waypointAnalyzerCard" role="document">
        <div class="modalHeader">
          <div>
            <h2 id="waypointAnalyzerTitle" class="modalTitle">Analyze DJI waypoint folder</h2>
            <p class="modalSubtitle">Scan Android/data/dji.go.v5/files/waypoint or a zip copy locally. Nothing is uploaded to a third party.</p>
          </div>
          <button class="modalClose" id="waypointAnalyzerClose" aria-label="Close" ${this.state === "analyzing" ? "disabled" : ""}>x</button>
        </div>
        <div class="modalBody">${this.body()}</div>
      </div>
    `;
    this.bind();
  }

  private body(): string {
    if (this.state === "success" && this.report) return this.successMarkup(this.report);
    if (this.state === "error") return this.errorMarkup();
    return this.idleMarkup();
  }

  private idleMarkup(): string {
    const steps = STEP_LABELS.map((label, index) => `
      <li class="${this.state === "analyzing" && index === 0 ? "pending" : ""}">
        <span class="stepDot">${this.state === "analyzing" && index === 0 ? "..." : ""}</span>
        <span class="stepLabel">${escape(label)}</span>
      </li>
    `).join("");
    return `
      <div class="wizardGrid">
        <div class="dropZone" id="waypointDropZone" tabindex="0">
          <div class="dropIcon">+</div>
          <div class="dropTitle">Drop the waypoint folder or a zip here</div>
          <div class="dropSub">${escape(this.fileLabel || "or choose the folder from your copied controller storage")}</div>
          <div class="modalActions centered">
            <button class="primaryCta compact" id="chooseWaypointFolder" ${this.state === "analyzing" ? "disabled" : ""}>Choose folder</button>
            <button class="chipBtn" id="chooseWaypointZip" ${this.state === "analyzing" ? "disabled" : ""}>Choose zip</button>
            <button class="chipBtn" id="analyzeConnectedPhone" ${this.state === "analyzing" ? "disabled" : ""}>Connected phone</button>
          </div>
          <input id="waypointFolderInput" type="file" multiple webkitdirectory hidden />
          <input id="waypointZipInput" type="file" accept=".zip,.kmz,application/zip,application/vnd.google-earth.kmz" hidden />
        </div>
        <div class="wizardSide">
          <ol class="wizardSteps">${steps}</ol>
          ${this.tutorialSearchMarkup()}
        </div>
      </div>
    `;
  }

  private successMarkup(report: WaypointDirectoryReport): string {
    const states = [
      ["Folder analyzed", report.states.folder_analyzed],
      ["Profile verified", report.states.profile_verified],
      ["Export ready", report.states.export_ready]
    ] as const;
    const actions = report.compatibility.blockers.length
      ? report.compatibility.blockers
      : report.compatibility.warnings;
    return `
      <div class="wizardSuccess">
        <div class="wizardSuccessIcon">${report.compatibility.profile_verified ? "✓" : "!"}</div>
        <div>
          <div class="wizardSuccessTitle">Waypoint directory report</div>
          <div class="wizardSuccessSub">${report.summary.file_count} files · ${report.summary.kmz_count} KMZ · compatibility ${report.compatibility.score}/100</div>
        </div>
      </div>
      <div class="compatStateGrid">
        ${states.map(([label, state]) => `
          <div class="compatState ${state.complete ? "done" : "todo"}">
            <span class="compatDot">${state.complete ? "✓" : "!"}</span>
            <strong>${escape(label)}</strong>
            <span>${escape(state.complete ? "Complete" : state.next_action)}</span>
          </div>
        `).join("")}
      </div>
      <div class="reportPlain">
        ${report.plain_language.map((line) => `<p>${escape(line)}</p>`).join("")}
      </div>
      ${actions.length ? `
        <div class="wizardCauses">
          ${actions.slice(0, 5).map((item) => `<li>${escape(String(item))}</li>`).join("")}
        </div>` : ""}
      <details class="wizardHelp">
        <summary>Expert details</summary>
        <div class="expertReport">
          <div><strong>Primary placeholder</strong><br><code>${escape(report.placeholder?.filename ?? "None")}</code></div>
          <div><strong>SHA-256</strong><br><code>${escape((report.placeholder?.sha256 ?? "none").slice(0, 24))}</code></div>
          <div><strong>Derived limits</strong><br><code>${escape(JSON.stringify(report.derived_limits, null, 2))}</code></div>
          <div><strong>Observed fields</strong><br><code>${escape(JSON.stringify(Object.keys(report.field_catalog).slice(0, 40), null, 2))}</code></div>
        </div>
      </details>
      ${this.tutorialSearchMarkup(report)}
      <div class="modalActions">
        <button class="chipBtn" id="analyzeAnotherBtn">Analyze another folder</button>
        <button class="primaryCta compact success" id="useWaypointReportBtn">${report.profile ? "Use verified profile" : "Use findings"}</button>
      </div>
    `;
  }

  private errorMarkup(): string {
    return `
      <div class="wizardError">
        <div class="wizardErrorIcon">!</div>
        <div>
          <div class="wizardErrorTitle">Folder analysis failed</div>
          <div class="wizardErrorSub">${escape(this.error)}</div>
        </div>
      </div>
      <ul class="wizardCauses">
        <li>Create a zip of the entire waypoint directory and try the zip option.</li>
        <li>If no KMZ is present, create a tiny waypoint mission in DJI Fly, save it, and import again.</li>
        <li>If Android hides the folder, copy it through USB or the controller file manager first.</li>
      </ul>
      <div class="modalActions">
        <button class="chipBtn" id="waypointRetryBtn">Try again</button>
        <button class="primaryCta compact" id="waypointErrorCloseBtn">Close</button>
      </div>
    `;
  }

  private tutorialSearchMarkup(report?: WaypointDirectoryReport): string {
    const tutorials = report?.tutorials ?? {
      "find-waypoint-folder": {
        title: "Find Android/data/dji.go.v5/files/waypoint",
        steps: [
          "Connect the controller or copied phone storage.",
          "Open Android/data/dji.go.v5/files/waypoint.",
          "Choose the whole waypoint folder here."
        ]
      },
      "zip-folder": {
        title: "Use a zip copy",
        steps: ["Zip the full waypoint folder.", "Choose the zip here.", "Do not edit controller files manually."]
      }
    };
    const query = this.tutorialQuery.trim().toLowerCase();
    const entries = Object.entries(tutorials)
      .filter(([, tutorial]) => !query || tutorial.title.toLowerCase().includes(query) || tutorial.steps.join(" ").toLowerCase().includes(query));
    return `
      <div class="tutorialBox">
        <div class="tutorialHeader">
          <strong>Show me how</strong>
          <input id="tutorialSearchInput" class="tutorialSearch" placeholder="Search steps" value="${escape(this.tutorialQuery)}" />
        </div>
        <div class="tutorialList">
          ${entries.map(([key, tutorial]) => `
            <details ${key === "find-waypoint-folder" ? "open" : ""}>
              <summary>${escape(tutorial.title)}</summary>
              <ol>${tutorial.steps.map((step) => `<li>${escape(step)}</li>`).join("")}</ol>
            </details>
          `).join("")}
        </div>
      </div>
    `;
  }

  private bind(): void {
    if (!this.overlay) return;
    this.overlay.querySelector<HTMLButtonElement>("#waypointAnalyzerClose")?.addEventListener("click", () => this.close());
    this.overlay.querySelector<HTMLButtonElement>("#chooseWaypointFolder")?.addEventListener("click", () => {
      this.overlay?.querySelector<HTMLInputElement>("#waypointFolderInput")?.click();
    });
    this.overlay.querySelector<HTMLButtonElement>("#chooseWaypointZip")?.addEventListener("click", () => {
      this.overlay?.querySelector<HTMLInputElement>("#waypointZipInput")?.click();
    });
    this.overlay.querySelector<HTMLButtonElement>("#analyzeConnectedPhone")?.addEventListener("click", () => {
      void this.analyzeConnectedPhone();
    });
    this.overlay.querySelector<HTMLInputElement>("#waypointFolderInput")?.addEventListener("change", (e) => {
      const input = e.target as HTMLInputElement;
      const files = [...(input.files ?? [])].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
      if (files.length) void this.analyze(files, "waypoint folder");
    });
    this.overlay.querySelector<HTMLInputElement>("#waypointZipInput")?.addEventListener("change", (e) => {
      const input = e.target as HTMLInputElement;
      const file = input.files?.[0];
      if (file) void this.analyze([{ file, path: file.name }], file.name);
    });
    const drop = this.overlay.querySelector<HTMLDivElement>("#waypointDropZone");
    drop?.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragOver"); });
    drop?.addEventListener("dragleave", () => drop.classList.remove("dragOver"));
    drop?.addEventListener("drop", async (e) => {
      e.preventDefault();
      drop.classList.remove("dragOver");
      const files = await collectDroppedFiles(e.dataTransfer);
      if (files.length) void this.analyze(files, files.length === 1 ? files[0].path : "dropped waypoint folder");
    });
    this.overlay.querySelector<HTMLInputElement>("#tutorialSearchInput")?.addEventListener("input", (e) => {
      this.tutorialQuery = (e.target as HTMLInputElement).value;
      this.render();
    });
    this.overlay.querySelector<HTMLButtonElement>("#analyzeAnotherBtn")?.addEventListener("click", () => {
      this.state = "idle";
      this.report = null;
      this.error = "";
      this.fileLabel = "";
      this.render();
    });
    this.overlay.querySelector<HTMLButtonElement>("#useWaypointReportBtn")?.addEventListener("click", () => {
      if (!this.report) return;
      this.host.onAnalyzed(this.report, this.report.profile ?? null, this.report.placeholder ?? null);
      this.close();
    });
    this.overlay.querySelector<HTMLButtonElement>("#waypointRetryBtn")?.addEventListener("click", () => {
      this.state = "idle";
      this.error = "";
      this.render();
    });
    this.overlay.querySelector<HTMLButtonElement>("#waypointErrorCloseBtn")?.addEventListener("click", () => this.close());
  }

  private async analyzeConnectedPhone(): Promise<void> {
    this.state = "analyzing";
    this.error = "";
    this.fileLabel = "connected phone";
    this.render();
    try {
      const discoveryResponse = await fetch("/api/waypoint/discover", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({})
      });
      const discovery = await discoveryResponse.json().catch(() => ({}));
      if (!discoveryResponse.ok) {
        throw new Error(discovery.error ?? `Phone discovery failed (HTTP ${discoveryResponse.status}).`);
      }
      const candidates = (discovery.candidates ?? []) as Array<Record<string, unknown>>;
      const best = candidates.find((c) => c.kind === "dji_waypoint_folder" && c.selectable !== false);
      if (!best) {
        throw new Error(
          discovery.windows_available === false
            ? "Windows PowerShell is not reachable, so the connected phone cannot be read."
            : "No DJI Fly waypoint folder was found on a connected phone. Open DJI Fly once so it creates the folder, then set the phone's USB mode to File transfer."
        );
      }
      const response = await fetch("/api/waypoint/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ waypoint_root: best.path, save_profile: true })
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error ?? `Analysis failed (HTTP ${response.status}).`);
      }
      this.report = await response.json() as WaypointDirectoryReport;
      this.state = "success";
      this.render();
    } catch (err) {
      this.error = (err as Error).message;
      this.state = "error";
      this.render();
    }
  }

  private async analyze(files: AnalyzerFile[], label: string): Promise<void> {
    this.state = "analyzing";
    this.fileLabel = `${files.length} file${files.length === 1 ? "" : "s"} selected`;
    this.render();
    try {
      const payload = {
        root_label: label,
        save_profile: true,
        files: await Promise.all(files.map(async ({ file, path }) => {
          const dataUrl = await readFileAsDataUrl(file);
          return {
            path,
            filename: file.name,
            last_modified: file.lastModified,
            content_base64: dataUrl.split(",", 2)[1] ?? ""
          };
        }))
      };
      const response = await fetch("/api/waypoint/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error ?? `Analysis failed (HTTP ${response.status}).`);
      }
      this.report = await response.json() as WaypointDirectoryReport;
      this.state = "success";
      this.render();
    } catch (err) {
      this.error = (err as Error).message;
      this.state = "error";
      this.render();
    }
  }
}

async function collectDroppedFiles(dataTransfer: DataTransfer | null): Promise<AnalyzerFile[]> {
  if (!dataTransfer) return [];
  const items = [...dataTransfer.items];
  const entries = items.map((item) => (item as any).webkitGetAsEntry?.()).filter(Boolean);
  if (entries.length) {
    const nested = await Promise.all(entries.map((entry) => walkEntry(entry)));
    return nested.flat();
  }
  return [...dataTransfer.files].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
}

function walkEntry(entry: any): Promise<AnalyzerFile[]> {
  if (entry.isFile) {
    return new Promise((resolve, reject) => {
      entry.file(
        (file: File) => resolve([{ file, path: String(entry.fullPath || file.name).replace(/^\/+/, "") }]),
        reject
      );
    });
  }
  if (!entry.isDirectory) return Promise.resolve([]);
  const reader = entry.createReader();
  const out: AnalyzerFile[] = [];
  return new Promise((resolve, reject) => {
    const readBatch = () => {
      reader.readEntries(async (entries: any[]) => {
        if (!entries.length) {
          resolve(out);
          return;
        }
        try {
          const nested = await Promise.all(entries.map((child) => walkEntry(child)));
          out.push(...nested.flat());
          readBatch();
        } catch (err) {
          reject(err);
        }
      }, reject);
    };
    readBatch();
  });
}

function escape(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]!));
}

