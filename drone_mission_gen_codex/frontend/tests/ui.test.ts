// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { Z, getSheetHeight, setSheetHeight } from "../src/ui/layers";
import { simplify } from "../src/ui/simplify";
import {
  categorize,
  humanize,
  isKnownAction,
  readinessLabel,
  readinessProgress,
  readinessState
} from "../src/ui/warnings";
import type { ValidationReport } from "../src/core/models";

describe("layer tokens", () => {
  it("orders layers from map up to alert", () => {
    expect(Z.map).toBeLessThan(Z.annotation);
    expect(Z.annotation).toBeLessThan(Z.chrome);
    expect(Z.chrome).toBeLessThan(Z.hint);
    expect(Z.hint).toBeLessThan(Z.sheet);
    expect(Z.sheet).toBeLessThan(Z.floating);
    expect(Z.floating).toBeLessThan(Z.popover);
    expect(Z.popover).toBeLessThan(Z.modal);
    expect(Z.modal).toBeLessThan(Z.toast);
    expect(Z.toast).toBeLessThan(Z.alert);
  });

  it("setSheetHeight writes the --sheet-h CSS variable", () => {
    setSheetHeight(168);
    expect(getSheetHeight()).toBe(168);
    setSheetHeight(520);
    expect(getSheetHeight()).toBe(520);
  });
});

describe("drawing simplify", () => {
  it("returns the input untouched when fewer than 3 points", () => {
    expect(simplify([], 5)).toEqual([]);
    expect(simplify([{ lat: 0, lon: 0 }], 5)).toHaveLength(1);
    expect(simplify([{ lat: 0, lon: 0 }, { lat: 1, lon: 1 }], 5)).toHaveLength(2);
  });

  it("removes points within tolerance", () => {
    // a straight line densely sampled — every middle point is colinear
    const dense = Array.from({ length: 21 }, (_, i) => ({ lat: 0, lon: i * 0.00001 }));
    const reduced = simplify(dense, 50);
    expect(reduced.length).toBeLessThan(dense.length);
    expect(reduced[0]).toEqual(dense[0]);
    expect(reduced[reduced.length - 1]).toEqual(dense[dense.length - 1]);
  });

  it("preserves significant corners", () => {
    const corners = [
      { lat: 0, lon: 0 },
      { lat: 0, lon: 0.001 },
      { lat: 0.001, lon: 0.001 },
      { lat: 0.001, lon: 0 }
    ];
    expect(simplify(corners, 1).length).toBe(corners.length);
  });
});

function makeReport(codes: { code: string; severity: "error" | "warning" | "info"; category?: "blocking" | "pilot_review" | "ready"; reviewed?: boolean }[]): ValidationReport {
  return {
    ok: !codes.some((c) => c.severity === "error"),
    issues: codes.map(({ code, severity, category, reviewed }) => ({ code, severity, category, reviewed, acknowledgement_id: category === "pilot_review" ? code : null, message: code })),
    dangerous_assumptions: [],
    stats: null
  };
}

describe("warnings", () => {
  it("humanizes known codes with action buttons", () => {
    const report = makeReport([{ code: "missing-placeholder-kmz", severity: "error" }]);
    const cards = humanize(report);
    expect(cards).toHaveLength(1);
    expect(cards[0].title.toLowerCase()).toContain("placeholder");
    expect(cards[0].actions.length).toBeGreaterThan(0);
    expect(cards[0].wizard).toBeTruthy();
  });

  it("falls back gracefully for unknown codes", () => {
    const report = makeReport([{ code: "totally-unknown-code", severity: "warning" }]);
    const cards = humanize(report);
    expect(cards).toHaveLength(1);
    expect(cards[0].title).toBe("totally-unknown-code");
  });

  it("categorizes into action / review / ready", () => {
    const report = makeReport([
      { code: "missing-placeholder-kmz", severity: "error" },
      { code: "high-wind-risk", severity: "warning" }
    ]);
    const groups = categorize(humanize(report));
    expect(groups.find((g) => g.key === "action")!.cards.length).toBeGreaterThan(0);
    expect(groups.find((g) => g.key === "review")!.cards.length).toBeGreaterThan(0);
    expect(groups.find((g) => g.key === "ready")!.cards.length).toBe(0);
  });

  it("readinessProgress counts ready cards", () => {
    const cards = humanize(makeReport([
      { code: "missing-placeholder-kmz", severity: "error" }
    ]));
    const p = readinessProgress(cards);
    expect(p.total).toBe(1);
    expect(p.resolved).toBe(0);
  });

  it("readinessState reflects export readiness and severity", () => {
    const ok = makeReport([]);
    expect(readinessState(ok, true)).toBe("good");
    const warn = makeReport([{ code: "high-wind-risk", severity: "warning" }]);
    expect(readinessState(warn, false)).toBe("warn");
    const bad = makeReport([{ code: "missing-rth-altitude", severity: "error" }]);
    expect(readinessState(bad, false)).toBe("bad");
  });

  it("readinessLabel switches by state", () => {
    expect(readinessLabel("good", true)).toBe("Export available");
    expect(readinessLabel("bad", false)).toBe("Mission file not valid");
    expect(readinessLabel("warn", false)).toBe("Pilot review required");
  });

  it("isKnownAction recognizes wizards and action verbs", () => {
    expect(isKnownAction("import-placeholder")).toBe(true);
    expect(isKnownAction("wizard:placeholder")).toBe(true);
    expect(isKnownAction("why:any")).toBe(true);
    expect(isKnownAction("use-safe-overlap")).toBe(true);
    expect(isKnownAction("capture-orthomosaic")).toBe(true);
    expect(isKnownAction("mark-reviewed:airspace-not-checked")).toBe(true);
    expect(isKnownAction("accept-risk:obstacle-avoidance-off")).toBe(true);
    expect(isKnownAction("do-something-random")).toBe(false);
  });

  it("keeps reviewed pilot cautions visible but counted as resolved", () => {
    const cards = humanize(makeReport([
      { code: "airspace-not-checked", severity: "warning", category: "pilot_review", reviewed: true }
    ]));
    expect(cards[0].category).toBe("review");
    expect(cards[0].reviewed).toBe(true);
    expect(cards[0].severity).toBe("good");
    expect(readinessProgress(cards)).toEqual({ resolved: 1, total: 1 });
  });
});
