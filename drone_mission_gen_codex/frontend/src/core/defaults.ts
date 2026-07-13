import type { CameraSpec, MissionSettings, MissionState } from "./models";

export const DEFAULT_CAMERA: CameraSpec = {
  name: "Operator-entered camera",
  image_width_px: 8064,
  image_height_px: 6048,
  sensor_width_mm: 13.2,
  sensor_height_mm: 8.8,
  focal_length_mm: 8.8,
  provenance: "Editable planning estimate. Replace with verified Mini 5 Pro sample/profile values before export."
};

export const DEFAULT_SETTINGS: MissionSettings = {
  name: "mini5_mapping_mission",
  mission_type: "polygon_grid",
  altitude_m: 70,
  speed_mps: 4.5,
  takeoff_security_height_m: 25,
  rth_height_m: 80,
  finish_action: "goHome",
  rc_lost_action: "goBack",
  height_mode: "relativeToStartPoint",
  min_safe_altitude_m: 30,
  max_regulatory_altitude_m: 120,
  frontal_overlap: 0.82,
  side_overlap: 0.78,
  gimbal_pitch_deg: -90,
  grid_angle_deg: 0,
  corridor_width_m: 80,
  orbit_radius_m: 40,
  capture_mode: "orthomosaic",
  capture_method: "interval",
  photo_interval_sec: 2,
  photo_spacing_m: null,
  photo_action_strategy: "manual_interval",
  hover_before_photo_sec: 0,
  obstacle_avoidance_mode: "bypass",
  obstacle_avoidance_confirmed: false,
  obstacle_avoidance_encoded: false,
  obstacle_avoidance_source: "not verified in imported DJI Fly files",
  trigger_mode: "interval",
  manual_interval_required: true,
  field_tested: false,
  pilot_notes: "",
  battery_capacity_min: 24,
  wind_risk: "moderate"
};

export function createDefaultState(): MissionState {
  return {
    version: 1,
    activeStep: 1,
    missionType: "polygon_grid",
    toolMode: "pan",
    polygon: [],
    centerline: [],
    manualPoints: [],
    poi: null,
    selectedVertex: null,
    settings: { ...DEFAULT_SETTINGS },
    camera: { ...DEFAULT_CAMERA },
    profile: null,
    placeholder: null,
    waypointReport: null,
    installTool: {
      waypointRoot: "",
      selectedPlaceholder: "",
      scanReport: null,
      dryRunReport: null,
      lastInstallReport: null
    },
    acknowledgements: {},
    exportPackage: "audit",
    pilotAuthorityConfirmed: false,
    preflight: {
      placeholder: false,
      sameController: false,
      airspace: false,
      terrain: false,
      rth: false,
      battery: false,
      bench: false,
      responsibility: false
    },
    allowOnlineGeocoder: false,
    basemap: "satellite",
    preferredBasemap: "satellite",
    theme: "dark",
    uiMode: "beginner",
    sheetMode: "collapsed",
    sheetCustomHeight: null,
    sheetCustomWidth: null,
    sheetPin: "bottom",
    drawing: { kind: null, finished: false },
    gridGenerated: false,
    firstRunDismissed: false,
    onlineLimitedNotice: false
  };
}

export const FOREST_PRESET = {
  frontal_overlap: 0.85,
  side_overlap: 0.82,
  speed_mps: 4,
  altitude_m: 75,
  gimbal_pitch_deg: -90
};
