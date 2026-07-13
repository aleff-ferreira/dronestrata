// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { createDefaultState } from "../src/core/defaults";
import type { MissionState } from "../src/core/models";
import { loadSavedState, saveState } from "../src/storage";


describe("saved mission state", () => {
  beforeEach(() => localStorage.clear());

  it("never restores a one-use DJI install plan", () => {
    const state = createDefaultState();
    state.installTool.dryRunReport = {
      ok: true,
      plan_id: "dji-plan-stale",
      expires_at: "2099-01-01T00:00:00Z"
    };
    saveState(state);

    const restored = loadSavedState();

    expect(restored.installTool.dryRunReport).toBeNull();
  });

  it("uses satellite imagery for a new online design", () => {
    const restored = loadSavedState();

    expect(restored.basemap).toBe("satellite");
    expect(restored.preferredBasemap).toBe("satellite");
  });

  it("migrates the legacy blank offline default to satellite imagery", () => {
    const legacy = createDefaultState() as Partial<MissionState>;
    legacy.basemap = "offline";
    delete legacy.preferredBasemap;
    localStorage.setItem("drone-mission-planner.project.v1", JSON.stringify(legacy));

    const restored = loadSavedState();

    expect(restored.basemap).toBe("satellite");
    expect(restored.preferredBasemap).toBe("satellite");
  });

  it("preserves an explicit offline basemap choice", () => {
    const state = createDefaultState();
    state.basemap = "offline";
    state.preferredBasemap = "offline";
    saveState(state);

    const restored = loadSavedState();

    expect(restored.basemap).toBe("offline");
    expect(restored.preferredBasemap).toBe("offline");
  });
});
