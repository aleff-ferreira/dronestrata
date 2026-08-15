import type { MissionState } from "../core/models";

export interface CtaSecondary {
  label: string;
  kind?: "default" | "warn" | "danger";
  action: () => void;
}

export interface CtaSpec {
  label: string;
  icon: string;
  kind?: "primary" | "danger" | "success";
  action?: () => void;
  disabled?: boolean;
  secondary?: CtaSecondary[];
}

export interface CtaContext {
  state: MissionState;
  hasGeometry: boolean;
  exportReady: boolean;
  exportOverridable: boolean;
  finishGeometry: () => void;
  cancelDrawing: () => void;
  popLastVertex: () => void;
  startPolygon: () => void;
  generateGrid: () => void;
  enterEdit: () => void;
  showValidation: () => void;
  exportKmz: () => void;
  simulate: () => void;
}

/**
 * Pure function from app state → primary CTA spec. No DOM here.
 */
export function ctaForState(ctx: CtaContext): CtaSpec {
  const { state } = ctx;

  if (state.drawing.kind === "polygon" || state.drawing.kind === "freehand") {
    const n = state.polygon.length;
    return {
      label: n >= 3 ? `Finish area (${n} corners)` : `Add at least 3 corners (${n}/3)`,
      icon: "✓",
      kind: n >= 3 ? "success" : "primary",
      disabled: n < 3,
      action: ctx.finishGeometry,
      secondary: [
        { label: "Cancel", action: ctx.cancelDrawing },
        { label: "Undo last", action: ctx.popLastVertex }
      ]
    };
  }

  if (state.drawing.kind === "rectangle") {
    return {
      label: state.polygon.length === 0 ? "Click to set the first corner" : "Click again to set the opposite corner",
      icon: "▱",
      action: () => { /* handled by map clicks */ },
      disabled: true,
      secondary: [{ label: "Cancel", action: ctx.cancelDrawing }]
    };
  }

  if (state.drawing.kind === "circle") {
    return {
      label: !state.poi ? "Click to set the center" : "Click again to set the radius",
      icon: "◎",
      action: () => { /* handled by map clicks */ },
      disabled: true,
      secondary: [{ label: "Cancel", action: ctx.cancelDrawing }]
    };
  }

  if (state.drawing.kind === "line") {
    const points = state.missionType === "corridor" ? state.centerline : state.manualPoints;
    return {
      label: points.length >= 2 ? `Finish line (${points.length} points)` : `Add at least 2 points (${points.length}/2)`,
      icon: "✓",
      kind: points.length >= 2 ? "success" : "primary",
      disabled: points.length < 2,
      action: ctx.finishGeometry,
      secondary: [
        { label: "Cancel", action: ctx.cancelDrawing },
        { label: "Undo last", action: ctx.popLastVertex }
      ]
    };
  }

  if (state.drawing.kind === "poi") {
    return {
      label: "Click on the map to place the point of interest",
      icon: "◎",
      action: () => { /* handled by map */ },
      disabled: true,
      secondary: [{ label: "Cancel", action: ctx.cancelDrawing }]
    };
  }

  if (!ctx.hasGeometry) {
    return {
      label: "Draw mapping area",
      icon: "✎",
      action: ctx.startPolygon
    };
  }

  if (!state.gridGenerated) {
    return {
      label: "Generate flight path",
      icon: "▶",
      action: ctx.generateGrid,
      secondary: [{ label: "Edit area", action: ctx.enterEdit }]
    };
  }

  if (ctx.exportReady) {
    return {
      label: "Export KMZ",
      icon: "↧",
      kind: "success",
      action: ctx.exportKmz,
      secondary: [{ label: "Simulate", action: ctx.simulate }]
    };
  }

  if (ctx.exportOverridable) {
    return {
      label: "Export with recorded override",
      icon: "↧",
      kind: "danger",
      action: ctx.exportKmz,
      secondary: [
        { label: "Review checks", action: ctx.showValidation },
        { label: "Simulate", action: ctx.simulate },
        { label: "Edit area", action: ctx.enterEdit }
      ]
    };
  }

  return {
    label: "Validate mission",
    icon: "✓",
    action: ctx.showValidation,
    secondary: [
      { label: "Simulate", action: ctx.simulate },
      { label: "Edit area", action: ctx.enterEdit }
    ]
  };
}

/** Render a CTA spec into an existing wrap element. */
export function renderCta(wrap: HTMLElement, spec: CtaSpec): void {
  wrap.innerHTML = "";
  const btn = document.createElement("button");
  btn.className = `primaryCta${spec.kind === "danger" ? " danger" : spec.kind === "success" ? " success" : ""}`;
  btn.id = "primaryCta";
  btn.innerHTML = `<span class="icon">${spec.icon}</span><span>${spec.label}</span>`;
  btn.disabled = Boolean(spec.disabled);
  btn.addEventListener("click", () => spec.action?.());
  wrap.appendChild(btn);

  if (spec.secondary?.length) {
    const row = document.createElement("div");
    row.className = "secondaryActions";
    spec.secondary.forEach((s) => {
      const sb = document.createElement("button");
      sb.className = `chipBtn${s.kind === "danger" ? " danger" : s.kind === "warn" ? " warn" : ""}`;
      sb.textContent = s.label;
      sb.addEventListener("click", () => s.action());
      row.appendChild(sb);
    });
    wrap.appendChild(row);
  }
}
