import type { CompatibilityProfile, PlaceholderReport } from "../core/models";
import { readFileAsDataUrl } from "../storage";

export interface VerifyStep {
  key: string;
  label: string;
  ok: boolean;
}

export interface VerifyResponse {
  profile: CompatibilityProfile;
  steps: VerifyStep[];
  placeholder: PlaceholderReport;
}

export interface VerifyError {
  message: string;
  placeholder?: PlaceholderReport;
}

export interface ProfileWizardHost {
  onVerified(profile: CompatibilityProfile, placeholder: PlaceholderReport): void;
}

const STEP_PLAN: VerifyStep[] = [
  { key: "file-loaded", label: "File loaded", ok: false },
  { key: "structure", label: "DJI mission structure found", ok: false },
  { key: "fields", label: "Mini 5 Pro fields detected", ok: false },
  { key: "actions", label: "Camera and action support reviewed", ok: false },
  { key: "fingerprint", label: "Fingerprint saved", ok: false }
];

const FAILURE_HINTS = [
  "Make sure you saved the placeholder from DJI Fly using your Mini 5 Pro and the same controller you'll fly with.",
  "Don't rename the file extension — it must end in .kmz.",
  "Some KMZ exporters only export track logs; you need a waypoint mission KMZ.",
  "If you used a different aircraft (Air, Mavic, Mini 4), the profile won't match — pick a Mini 5 Pro placeholder."
];

/**
 * In-app DJI Fly placeholder verification wizard.
 *
 * The wizard is a self-contained dismissible modal that:
 *   1. accepts a KMZ via drag-drop or file picker
 *   2. POSTs it to /api/profile/verify
 *   3. shows a friendly progress sequence
 *   4. invites the user to "Use this verified profile"
 *
 * No CLI commands are ever shown to the user.
 */
export class ProfileWizard {
  private host: ProfileWizardHost;
  private overlay: HTMLDivElement | null = null;
  private steps: VerifyStep[] = STEP_PLAN.map((s) => ({ ...s }));
  private state: "idle" | "loading" | "success" | "error" = "idle";
  private result: VerifyResponse | null = null;
  private error: VerifyError | null = null;
  private currentFileName: string | null = null;
  private escHandler = (e: KeyboardEvent) => { if (e.key === "Escape") this.close(); };

  constructor(host: ProfileWizardHost) {
    this.host = host;
  }

  open(): void {
    if (this.overlay) return;
    this.steps = STEP_PLAN.map((s) => ({ ...s }));
    this.state = "idle";
    this.result = null;
    this.error = null;
    this.currentFileName = null;

    const overlay = document.createElement("div");
    overlay.className = "modalOverlay";
    overlay.id = "profileWizardOverlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-labelledby", "profileWizardTitle");
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay && this.state !== "loading") this.close();
    });
    document.body.appendChild(overlay);
    this.overlay = overlay;

    document.addEventListener("keydown", this.escHandler);
    this.render();
    // focus the file picker for keyboard users
    requestAnimationFrame(() => {
      this.overlay?.querySelector<HTMLButtonElement>("#wizardPickBtn")?.focus();
    });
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
      <div class="modalCard wizardCard" role="document">
        <div class="modalHeader">
          <div>
            <h2 id="profileWizardTitle" class="modalTitle">Verify your Mini 5 Pro profile</h2>
            <p class="modalSubtitle">Drop a placeholder KMZ from DJI Fly here. We'll inspect it locally and unlock export.</p>
          </div>
          <button class="modalClose" id="wizardCloseBtn" aria-label="Close" ${this.state === "loading" ? "disabled" : ""}>✕</button>
        </div>
        <div class="modalBody">
          ${this.bodyMarkup()}
        </div>
      </div>
    `;
    this.bind();
  }

  private bodyMarkup(): string {
    if (this.state === "success" && this.result) return this.successMarkup(this.result);
    if (this.state === "error" && this.error) return this.errorMarkup(this.error);
    return this.idleMarkup();
  }

  private idleMarkup(): string {
    const stepsHtml = this.steps.map((s) => `
      <li class="${s.ok ? "ok" : ""} ${this.state === "loading" && !s.ok ? "pending" : ""}">
        <span class="stepDot">${s.ok ? "✓" : ""}</span>
        <span class="stepLabel">${s.label}</span>
      </li>
    `).join("");
    return `
      <div class="dropZone" id="wizardDropZone" tabindex="0" aria-label="Drop a KMZ here or pick a file">
        <div class="dropIcon">↥</div>
        <div class="dropTitle">Drop your DJI Fly placeholder .kmz here</div>
        <div class="dropSub">${this.currentFileName ?? "or pick a file from your device"}</div>
        <button class="primaryCta compact" id="wizardPickBtn" ${this.state === "loading" ? "disabled" : ""}>
          ${this.state === "loading" ? "Verifying…" : "Choose file"}
        </button>
        <input type="file" accept=".kmz,application/vnd.google-earth.kmz,application/zip" id="wizardFileInput" hidden />
      </div>
      <ol class="wizardSteps" aria-live="polite">${stepsHtml}</ol>
      <details class="wizardHelp">
        <summary>How do I make a placeholder?</summary>
        <ol class="wizardHelpList">
          <li>Open DJI Fly on your phone with the Mini 5 Pro powered on.</li>
          <li>Create a tiny waypoint mission (2–3 points) somewhere safe.</li>
          <li>Save it. Use DJI Fly's share / export option to get a .kmz.</li>
          <li>Transfer that .kmz to this device (USB, AirDrop, cloud, email).</li>
          <li>Drop it into this window.</li>
        </ol>
        <p class="tinyHint">We never upload it. Inspection happens on your local backend.</p>
      </details>
    `;
  }

  private successMarkup(r: VerifyResponse): string {
    const stepsHtml = r.steps.map((s) => `
      <li class="ok"><span class="stepDot">✓</span><span class="stepLabel">${escape(s.label)}</span></li>
    `).join("");
    return `
      <div class="wizardSuccess">
        <div class="wizardSuccessIcon">✓</div>
        <div>
          <div class="wizardSuccessTitle">Profile verified</div>
          <div class="wizardSuccessSub">${escape(r.profile.aircraft_name)} · ${escape(r.profile.profile_name)}</div>
        </div>
      </div>
      <ol class="wizardSteps">${stepsHtml}</ol>
      <div class="wizardSummary">
        <div><span class="muted">Drone enum</span><strong>${r.profile.observed_fields ? Object.keys(r.profile.observed_fields).length : 0} WPML fields recognised</strong></div>
        <div><span class="muted">Placeholder fingerprint</span><strong>${escape(r.placeholder.sha256.slice(0, 12))}…</strong></div>
        <div><span class="muted">Verified hashes on profile</span><strong>${r.profile.verified_sample_hashes.length}</strong></div>
      </div>
      <div class="modalActions">
        <button class="chipBtn" id="wizardAnotherBtn">Verify another file</button>
        <button class="primaryCta compact success" id="wizardUseBtn">Use this verified profile</button>
      </div>
    `;
  }

  private errorMarkup(err: VerifyError): string {
    return `
      <div class="wizardError">
        <div class="wizardErrorIcon">!</div>
        <div>
          <div class="wizardErrorTitle">This KMZ does not look like a DJI Fly waypoint placeholder from your Mini 5 Pro</div>
          <div class="wizardErrorSub">${escape(err.message)}</div>
        </div>
      </div>
      <h4 class="wizardSectionTitle">Likely causes</h4>
      <ul class="wizardCauses">
        ${FAILURE_HINTS.map((h) => `<li>${escape(h)}</li>`).join("")}
      </ul>
      <div class="modalActions">
        <button class="chipBtn" id="wizardRetryBtn">Choose another file</button>
        <button class="primaryCta compact" id="wizardCloseDoneBtn">Close</button>
      </div>
    `;
  }

  private bind(): void {
    if (!this.overlay) return;

    this.overlay.querySelector<HTMLButtonElement>("#wizardCloseBtn")?.addEventListener("click", () => this.close());

    const drop = this.overlay.querySelector<HTMLDivElement>("#wizardDropZone");
    const input = this.overlay.querySelector<HTMLInputElement>("#wizardFileInput");
    const pick = this.overlay.querySelector<HTMLButtonElement>("#wizardPickBtn");
    pick?.addEventListener("click", () => input?.click());
    input?.addEventListener("change", () => {
      const f = input.files?.[0];
      if (f) void this.verify(f);
    });
    drop?.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragOver"); });
    drop?.addEventListener("dragleave", () => drop.classList.remove("dragOver"));
    drop?.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("dragOver");
      const f = e.dataTransfer?.files?.[0];
      if (f) void this.verify(f);
    });

    this.overlay.querySelector<HTMLButtonElement>("#wizardAnotherBtn")?.addEventListener("click", () => {
      this.steps = STEP_PLAN.map((s) => ({ ...s }));
      this.state = "idle";
      this.result = null;
      this.currentFileName = null;
      this.render();
    });
    this.overlay.querySelector<HTMLButtonElement>("#wizardUseBtn")?.addEventListener("click", () => {
      if (this.result) this.host.onVerified(this.result.profile, this.result.placeholder);
      this.close();
    });
    this.overlay.querySelector<HTMLButtonElement>("#wizardRetryBtn")?.addEventListener("click", () => {
      this.steps = STEP_PLAN.map((s) => ({ ...s }));
      this.state = "idle";
      this.error = null;
      this.render();
    });
    this.overlay.querySelector<HTMLButtonElement>("#wizardCloseDoneBtn")?.addEventListener("click", () => this.close());
  }

  private async verify(file: File): Promise<void> {
    this.state = "loading";
    this.currentFileName = file.name;
    this.steps = STEP_PLAN.map((s) => ({ ...s }));
    this.render();

    try {
      const dataUrl = await readFileAsDataUrl(file);
      const contentBase64 = dataUrl.split(",", 2)[1] ?? "";
      this.markStep("file-loaded", true);
      this.render();

      const response = await fetch("/api/profile/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, content_base64: contentBase64 })
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        this.error = {
          message: data.error ?? `Verification failed (HTTP ${response.status}).`,
          placeholder: data.placeholder
        };
        this.state = "error";
        this.render();
        return;
      }

      const data = await response.json() as VerifyResponse;
      // animate the remaining steps using server-confirmed sequence
      for (const s of data.steps) {
        this.markStep(s.key, s.ok);
        this.render();
        await delay(180);
      }
      this.result = data;
      this.state = "success";
      this.render();
    } catch (err) {
      this.error = {
        message: `Could not reach the paired dronestrata backend: ${(err as Error).message}. Start it with \`./start.sh\` and try again.`
      };
      this.state = "error";
      this.render();
    }
  }

  private markStep(key: string, ok: boolean): void {
    this.steps = this.steps.map((s) => s.key === key ? { ...s, ok } : s);
  }
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function escape(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]!));
}
