import type { MissionState } from "../core/models";

export interface OnboardingHost {
  startPolygon(): void;
  startLine(): void;
  startPoi(): void;
  focusSearch(): void;
  saveState(): void;
}

/**
 * First-run modal + persistent on-map empty state + always-available
 * "Need help?" chip in the topbar so the assistant is never irretrievable.
 *
 * Dismissal model:
 *   - The modal is dismissible via × button, Escape, backdrop click, "I'll
 *     explore on my own", or by selecting one of the three choices.
 *   - Dismissal flips state.firstRunDismissed = true (persisted to localStorage
 *     by the caller via host.saveState).
 *   - Once dismissed, the modal NEVER reappears automatically. The user can
 *     reopen it manually via the "Need help?" topbar chip.
 *   - The modal also auto-hides whenever the mission has any geometry, even if
 *     firstRunDismissed is still false (e.g. project loaded from disk).
 */
export class Onboarding {
  private state: MissionState;
  private host: OnboardingHost;
  private escHandler = (e: KeyboardEvent) => {
    if (e.key === "Escape" && !this.isHidden()) this.dismiss(true);
  };

  constructor(state: MissionState, host: OnboardingHost) {
    this.state = state;
    this.host = host;
    document.addEventListener("keydown", this.escHandler);
    this.bindModal();
    this.bindHelpChip();
  }

  /** Remove global listeners. Useful for tests; in production we run once. */
  destroy(): void {
    document.removeEventListener("keydown", this.escHandler);
  }

  /** Called from the orchestrator on every render. */
  refresh(hasGeometry: boolean, hasDrawing: boolean): void {
    this.refreshFirstRun(hasGeometry);
    this.refreshEmptyPill(hasGeometry, hasDrawing);
    this.refreshHelpChip(hasGeometry);
  }

  /** Manually open the modal — used by the help chip. */
  reopen(): void {
    const overlay = document.getElementById("firstRun");
    if (!overlay) return;
    overlay.hidden = false;
    overlay.querySelector<HTMLButtonElement>("[data-choice='polygon']")?.focus();
  }

  private isHidden(): boolean {
    return Boolean(document.getElementById("firstRun")?.hidden);
  }

  private dismiss(persist: boolean): void {
    const overlay = document.getElementById("firstRun");
    if (!overlay) return;
    overlay.hidden = true;
    if (persist) {
      this.state.firstRunDismissed = true;
      this.host.saveState();
    }
    this.refreshHelpChip(this.hasMission());
  }

  private hasMission(): boolean {
    return Boolean(
      this.state.polygon.length
      || this.state.centerline.length
      || this.state.manualPoints.length
      || this.state.poi
    );
  }

  private bindModal(): void {
    const overlay = document.getElementById("firstRun");
    if (!overlay) return;

    // Backdrop click dismisses (only when clicking the backdrop, not the panel).
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay) this.dismiss(true);
    });

    // Close button — added in main.ts markup; also injected here defensively.
    overlay.querySelector<HTMLButtonElement>("#firstRunClose")?.addEventListener("click", () => this.dismiss(true));

    overlay.querySelectorAll<HTMLButtonElement>("[data-choice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const choice = btn.dataset.choice;
        this.dismiss(true);
        if (choice === "polygon") this.host.startPolygon();
        else if (choice === "line") this.host.startLine();
        else if (choice === "poi") this.host.startPoi();
      });
    });

    document.getElementById("firstRunSkip")?.addEventListener("click", () => this.dismiss(true));
  }

  private bindHelpChip(): void {
    document.getElementById("helpChip")?.addEventListener("click", () => this.reopen());
  }

  private refreshFirstRun(hasGeometry: boolean): void {
    const overlay = document.getElementById("firstRun");
    if (!overlay) return;
    // The modal is *only* opened automatically on a true first run: no
    // geometry AND not previously dismissed. After that the user must click
    // the "Need help?" chip to reopen it.
    if (this.state.firstRunDismissed || hasGeometry) {
      overlay.hidden = true;
      return;
    }
    if (overlay.hidden) {
      overlay.hidden = false;
      requestAnimationFrame(() => {
        overlay.querySelector<HTMLButtonElement>("[data-choice='polygon']")?.focus();
      });
    }
  }

  private refreshEmptyPill(hasGeometry: boolean, hasDrawing: boolean): void {
    const pill = document.getElementById("emptyStatePill");
    if (!pill) return;
    if (hasGeometry || hasDrawing) {
      pill.hidden = true;
      return;
    }
    pill.hidden = false;
    pill.innerHTML = `
      <span class="es-icon" aria-hidden="true">✎</span>
      <span class="es-text"><strong>Start your mission.</strong> Search a place or draw an area to begin.</span>
      <button class="es-action" id="emptyStateDraw">Draw area</button>
      <button class="es-action" id="emptyStateSearch" style="background:var(--surface-3);color:var(--ink);">Search</button>
    `;
    document.getElementById("emptyStateDraw")!.onclick = () => this.host.startPolygon();
    document.getElementById("emptyStateSearch")!.onclick = () => this.host.focusSearch();
  }

  private refreshHelpChip(hasGeometry: boolean): void {
    const chip = document.getElementById("helpChip");
    if (!chip) return;
    // Show the chip once the modal has been dismissed OR a mission exists.
    chip.hidden = !this.state.firstRunDismissed && !hasGeometry;
  }
}
