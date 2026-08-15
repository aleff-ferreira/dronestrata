// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ProfileWizard } from "../src/ui/profileWizard";

function fakeFile(name: string): File {
  const blob = new Blob(["fake-kmz"], { type: "application/zip" });
  return new File([blob], name, { type: "application/vnd.google-earth.kmz" });
}

const VERIFIED_PROFILE = {
  profile_name: "verified-mini5pro",
  aircraft_name: "DJI Mini 5 Pro",
  verified: true,
  drone_info: { drone_enum_value: 99, drone_sub_enum_value: 1, provenance: "" },
  payload_info: { payload_enum_value: 67, payload_position_index: 0, payload_lens_index: null, provenance: "" },
  camera: null,
  max_waypoints: 200,
  min_speed_mps: 1,
  max_speed_mps: 10,
  min_altitude_m: 20,
  max_regulatory_altitude_m: 120,
  max_mission_distance_m: 18000,
  nominal_flight_time_min: 24,
  min_battery_reserve_percent: 30,
  action_support: { takePhoto: false },
  observed_fields: { droneEnumValue: "confirmed-unsafe-to-change" },
  verified_sample_hashes: ["abc1234567890abcdef"],
  field_tested: false,
  notes: []
};

const PLACEHOLDER = {
  filename: "test.kmz",
  sha256: "abc1234567890abcdef",
  has_template: true,
  has_waylines: true,
  entries: ["wpmz/template.kml", "wpmz/waylines.wpml"],
  values: {},
  classification: { droneEnumValue: "confirmed-unsafe-to-change" }
};

describe("ProfileWizard", () => {
  beforeEach(() => { document.body.innerHTML = ""; });
  afterEach(() => vi.restoreAllMocks());

  it("opens, shows the drop zone and steps, and supports Escape close", () => {
    const wizard = new ProfileWizard({ onVerified: vi.fn() });
    wizard.open();
    expect(document.getElementById("profileWizardOverlay")).toBeTruthy();
    expect(document.getElementById("wizardDropZone")).toBeTruthy();
    expect(document.querySelectorAll(".wizardSteps li").length).toBe(5);

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(document.getElementById("profileWizardOverlay")).toBeNull();
  });

  it("close button dismisses", () => {
    new ProfileWizard({ onVerified: vi.fn() }).open();
    document.getElementById("wizardCloseBtn")!.click();
    expect(document.getElementById("profileWizardOverlay")).toBeNull();
  });

  it("on success, marks every step ok and emits onVerified when 'Use this' is clicked", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({
        profile: VERIFIED_PROFILE,
        steps: [
          { key: "file-loaded", ok: true, label: "File loaded" },
          { key: "structure", ok: true, label: "DJI mission structure found" },
          { key: "fields", ok: true, label: "Mini 5 Pro fields detected" },
          { key: "actions", ok: true, label: "Camera and action support reviewed" },
          { key: "fingerprint", ok: true, label: "Fingerprint saved" }
        ],
        placeholder: PLACEHOLDER
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    )));

    const onVerified = vi.fn();
    const wizard = new ProfileWizard({ onVerified });
    wizard.open();

    // Trigger verify(file) directly via the file input change.
    const input = document.getElementById("wizardFileInput") as HTMLInputElement;
    Object.defineProperty(input, "files", { value: [fakeFile("test.kmz")] });
    input.dispatchEvent(new Event("change"));

    await vi.waitFor(() => {
      const useBtn = document.getElementById("wizardUseBtn");
      expect(useBtn).toBeTruthy();
    }, { timeout: 3000 });

    document.getElementById("wizardUseBtn")!.click();
    expect(onVerified).toHaveBeenCalledTimes(1);
    expect(onVerified.mock.calls[0][0].verified).toBe(true);
    expect(document.getElementById("profileWizardOverlay")).toBeNull();
  });

  it("on failure, shows the friendly diagnostic with recovery options", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({ error: "KMZ does not look like a DJI Fly waypoint placeholder" }),
      { status: 422, headers: { "Content-Type": "application/json" } }
    )));

    const onVerified = vi.fn();
    new ProfileWizard({ onVerified }).open();

    const input = document.getElementById("wizardFileInput") as HTMLInputElement;
    Object.defineProperty(input, "files", { value: [fakeFile("not-a-real.kmz")] });
    input.dispatchEvent(new Event("change"));

    await vi.waitFor(() => {
      expect(document.querySelector(".wizardError")).toBeTruthy();
    }, { timeout: 3000 });

    expect(document.querySelector(".wizardErrorTitle")!.textContent).toMatch(/does not look like/i);
    expect(document.querySelectorAll(".wizardCauses li").length).toBeGreaterThan(0);
    expect(onVerified).not.toHaveBeenCalled();

    document.getElementById("wizardRetryBtn")!.click();
    expect(document.getElementById("wizardDropZone")).toBeTruthy();
  });
});
