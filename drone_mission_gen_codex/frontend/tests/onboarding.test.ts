// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Onboarding } from "../src/ui/onboarding";
import { createDefaultState } from "../src/core/defaults";
import type { MissionState } from "../src/core/models";

function mountShell(): void {
  document.body.innerHTML = `
    <button id="helpChip" hidden></button>
    <div id="emptyStatePill" hidden></div>
    <div id="firstRun" hidden role="dialog">
      <div class="panel">
        <button id="firstRunClose"></button>
        <button data-choice="polygon"></button>
        <button data-choice="line"></button>
        <button data-choice="poi"></button>
        <button id="firstRunSkip"></button>
      </div>
    </div>
  `;
}

const instances: Onboarding[] = [];
function makeOnboarding(state: MissionState, host: ReturnType<typeof mkHost>): Onboarding {
  const o = new Onboarding(state, host);
  instances.push(o);
  return o;
}

function mkState(overrides: Partial<MissionState> = {}): MissionState {
  return { ...createDefaultState(), ...overrides };
}

function mkHost() {
  return {
    startPolygon: vi.fn(),
    startLine: vi.fn(),
    startPoi: vi.fn(),
    focusSearch: vi.fn(),
    saveState: vi.fn()
  };
}

describe("Onboarding modal", () => {
  beforeEach(() => mountShell());
  afterEach(() => { instances.forEach((o) => o.destroy()); instances.length = 0; });

  it("opens automatically on first run, hides once dismissed", () => {
    const state = mkState();
    const host = mkHost();
    const onboarding = makeOnboarding(state, host);
    onboarding.refresh(false, false);
    expect(document.getElementById("firstRun")!.hidden).toBe(false);

    document.getElementById("firstRunClose")!.click();
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
    expect(state.firstRunDismissed).toBe(true);
    expect(host.saveState).toHaveBeenCalled();
  });

  it("Escape dismisses and persists", () => {
    const state = mkState();
    const onboarding = makeOnboarding(state, mkHost());
    onboarding.refresh(false, false);
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
    expect(state.firstRunDismissed).toBe(true);
  });

  it("backdrop click dismisses; panel click does not", () => {
    const state = mkState();
    makeOnboarding(state, mkHost()).refresh(false, false);
    const overlay = document.getElementById("firstRun")!;

    // Click on the panel itself — should NOT dismiss
    const panelClick = new MouseEvent("click", { bubbles: true });
    overlay.querySelector(".panel")!.dispatchEvent(panelClick);
    expect(overlay.hidden).toBe(false);

    // Click on the backdrop (overlay element itself) — should dismiss
    const backdropClick = new MouseEvent("click", { bubbles: true });
    Object.defineProperty(backdropClick, "target", { value: overlay });
    overlay.dispatchEvent(backdropClick);
    expect(overlay.hidden).toBe(true);
    expect(state.firstRunDismissed).toBe(true);
  });

  it("'I'll explore on my own' dismisses", () => {
    const state = mkState();
    makeOnboarding(state, mkHost()).refresh(false, false);
    document.getElementById("firstRunSkip")!.click();
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
    expect(state.firstRunDismissed).toBe(true);
  });

  it("choice button dismisses and triggers the host action", () => {
    const state = mkState();
    const host = mkHost();
    makeOnboarding(state, host).refresh(false, false);
    document.querySelector<HTMLButtonElement>("[data-choice='polygon']")!.click();
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
    expect(state.firstRunDismissed).toBe(true);
    expect(host.startPolygon).toHaveBeenCalled();
  });

  it("never auto-reopens after dismissal", () => {
    const state = mkState({ firstRunDismissed: true });
    const onboarding = makeOnboarding(state, mkHost());
    onboarding.refresh(false, false);
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
    onboarding.refresh(false, true);
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
    onboarding.refresh(true, false);
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
  });

  it("auto-hides when geometry exists even if not yet dismissed", () => {
    const state = mkState();
    makeOnboarding(state, mkHost()).refresh(true, false);
    expect(document.getElementById("firstRun")!.hidden).toBe(true);
  });

  it("'Need help?' chip becomes visible after dismissal and reopens the panel", () => {
    const state = mkState();
    const onboarding = makeOnboarding(state, mkHost());
    onboarding.refresh(false, false);
    document.getElementById("firstRunSkip")!.click();
    onboarding.refresh(false, false);
    expect(document.getElementById("helpChip")!.hidden).toBe(false);
    onboarding.reopen();
    expect(document.getElementById("firstRun")!.hidden).toBe(false);
  });

  it("empty-state pill renders when no geometry and no active drawing", () => {
    const state = mkState({ firstRunDismissed: true });
    makeOnboarding(state, mkHost()).refresh(false, false);
    expect(document.getElementById("emptyStatePill")!.hidden).toBe(false);
    expect(document.getElementById("emptyStateDraw")).toBeTruthy();
  });
});
