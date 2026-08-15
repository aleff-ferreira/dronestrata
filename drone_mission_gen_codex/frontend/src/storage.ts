import {
  decodeAcquisitionPlan,
  encodeAcquisitionPlan,
  type PersistedAcquisitionPlan
} from "./core/acquisitionPlan";
import { createDefaultState } from "./core/defaults";
import type { MissionState } from "./core/models";

const KEY = "drone-mission-planner.project.v1";
const ACQUISITION_PLAN_KEY = "drone-mission-planner.acquisition-plan.v1";

export function loadSavedState(): MissionState {
  const fallback = createDefaultState();
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) {
      if (navigator.onLine === false) fallback.basemap = "offline";
      return fallback;
    }
    const parsed = JSON.parse(raw) as MissionState;
    const preferredBasemap = parsed.preferredBasemap
      ?? (parsed.basemap && parsed.basemap !== "offline" ? parsed.basemap : fallback.preferredBasemap);
    const basemap = navigator.onLine === false && preferredBasemap !== "offline"
      ? "offline"
      : preferredBasemap;
    return {
      ...fallback,
      ...parsed,
      settings: { ...fallback.settings, ...parsed.settings },
      camera: { ...fallback.camera, ...parsed.camera },
      installTool: {
        ...fallback.installTool,
        ...(parsed.installTool ?? {}),
        // Install plans are short-lived, one-use server capabilities. Never
        // restore one from browser storage after a reload.
        dryRunReport: null
      },
      preflight: { ...fallback.preflight, ...parsed.preflight },
      acknowledgements: { ...fallback.acknowledgements, ...(parsed.acknowledgements ?? {}) },
      exportPackage: parsed.exportPackage ?? fallback.exportPackage,
      pilotAuthorityConfirmed: Boolean(parsed.pilotAuthorityConfirmed),
      basemap,
      preferredBasemap
    };
  } catch {
    return fallback;
  }
}

export function saveState(state: MissionState): void {
  localStorage.setItem(KEY, JSON.stringify(state));
}

export type AcquisitionPlanRestore =
  | { status: "none" }
  | { status: "invalid" }
  | { status: "plan"; plan: PersistedAcquisitionPlan };

export function loadSavedAcquisitionPlan(): AcquisitionPlanRestore {
  try {
    const raw = localStorage.getItem(ACQUISITION_PLAN_KEY);
    if (raw === null) return { status: "none" };
    const plan = decodeAcquisitionPlan(raw);
    return plan ? { status: "plan", plan } : { status: "invalid" };
  } catch {
    return { status: "none" };
  }
}

export function saveAcquisitionPlan(plan: PersistedAcquisitionPlan): void {
  localStorage.setItem(ACQUISITION_PLAN_KEY, encodeAcquisitionPlan(plan));
}

export function clearAcquisitionPlan(): void {
  localStorage.removeItem(ACQUISITION_PLAN_KEY);
}

export function downloadJson(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function readFile(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => resolve(String(reader.result));
    reader.readAsText(file);
  });
}

export function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => resolve(String(reader.result));
    reader.readAsDataURL(file);
  });
}
