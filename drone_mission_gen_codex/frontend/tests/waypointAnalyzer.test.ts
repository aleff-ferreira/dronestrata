// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { WaypointAnalyzer } from "../src/ui/waypointAnalyzer";

function fakeFile(name: string): File {
  const blob = new Blob(["fake-zip"], { type: "application/zip" });
  return new File([blob], name, { type: "application/zip" });
}

const REPORT = {
  clean_room_notice: "local only",
  summary: {
    root_label: "waypoint.zip",
    file_count: 8,
    kmz_count: 2,
    capability_file_count: 5,
    metadata_file_count: 1,
    saved_mission_count: 2,
    valid_placeholder_count: 1,
    duplicate_hash_group_count: 0
  },
  plain_language: [
    "We found 2 saved DJI Fly waypoint missions.",
    "We found waypoint capability files from this controller."
  ],
  capabilities: [],
  kmz_files: [],
  saved_missions: [],
  field_catalog: { droneEnumValue: { status: "unsafe_official_observed" } },
  derived_limits: { speed_min_mps: 0.1, speed_max_mps: 15 },
  compatibility: {
    score: 90,
    level: "high",
    profile_verified: true,
    export_ready: false,
    blockers: [],
    warnings: []
  },
  states: {
    folder_analyzed: { complete: true, missing: [], next_action: "Review findings" },
    profile_verified: { complete: true, missing: [], next_action: "Use verified profile" },
    export_ready: { complete: false, missing: ["Complete preflight"], next_action: "Plan mission" }
  },
  placeholder: {
    filename: "placeholder.kmz",
    sha256: "abc1234567890abcdef",
    has_template: true,
    has_waylines: true,
    entries: ["wpmz/template.kml", "wpmz/waylines.wpml"],
    values: {},
    classification: {}
  },
  profile: {
    profile_name: "mini5pro",
    aircraft_name: "DJI Mini 5 Pro",
    verified: true,
    field_tested: false,
    max_waypoints: 200,
    min_speed_mps: 0.1,
    max_speed_mps: 15,
    min_altitude_m: 20,
    max_regulatory_altitude_m: 120,
    max_mission_distance_m: 18000,
    nominal_flight_time_min: 24,
    min_battery_reserve_percent: 30,
    camera: null,
    action_support: { takePhoto: false },
    observed_fields: { droneEnumValue: "unsafe_official_observed" },
    verified_sample_hashes: ["abc1234567890abcdef"],
    notes: []
  },
  tutorials: {
    "find-waypoint-folder": {
      title: "Find the DJI Fly waypoint folder",
      steps: ["Open Android/data/dji.go.v5/files/waypoint."]
    }
  }
};

describe("WaypointAnalyzer", () => {
  beforeEach(() => { document.body.innerHTML = ""; });
  afterEach(() => vi.restoreAllMocks());

  it("opens with folder and zip choices", () => {
    const analyzer = new WaypointAnalyzer({ onAnalyzed: vi.fn() });
    analyzer.open();
    expect(document.getElementById("waypointAnalyzerOverlay")).toBeTruthy();
    expect(document.getElementById("chooseWaypointFolder")).toBeTruthy();
    expect(document.getElementById("chooseWaypointZip")).toBeTruthy();
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(document.getElementById("waypointAnalyzerOverlay")).toBeNull();
  });

  it("posts selected zip to the local analyzer and emits findings", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify(REPORT),
      { status: 200, headers: { "Content-Type": "application/json" } }
    )));
    const onAnalyzed = vi.fn();
    new WaypointAnalyzer({ onAnalyzed }).open();

    const input = document.getElementById("waypointZipInput") as HTMLInputElement;
    Object.defineProperty(input, "files", { value: [fakeFile("waypoint.zip")] });
    input.dispatchEvent(new Event("change"));

    await vi.waitFor(() => {
      expect(document.getElementById("useWaypointReportBtn")).toBeTruthy();
    }, { timeout: 3000 });

    expect(fetch).toHaveBeenCalledWith("/api/waypoint/analyze", expect.objectContaining({ method: "POST" }));
    document.getElementById("useWaypointReportBtn")!.click();
    expect(onAnalyzed).toHaveBeenCalledTimes(1);
    expect(onAnalyzed.mock.calls[0][0].compatibility.score).toBe(90);
    expect(onAnalyzed.mock.calls[0][1].verified).toBe(true);
  });

  it("shows recovery guidance on analyzer failure", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({ error: "No KMZ waypoint mission files were found." }),
      { status: 422, headers: { "Content-Type": "application/json" } }
    )));
    new WaypointAnalyzer({ onAnalyzed: vi.fn() }).open();
    const input = document.getElementById("waypointZipInput") as HTMLInputElement;
    Object.defineProperty(input, "files", { value: [fakeFile("bad.zip")] });
    input.dispatchEvent(new Event("change"));
    await vi.waitFor(() => {
      expect(document.querySelector(".wizardError")).toBeTruthy();
    }, { timeout: 3000 });
    expect(document.querySelector(".wizardErrorSub")!.textContent).toContain("No KMZ");
  });
});
