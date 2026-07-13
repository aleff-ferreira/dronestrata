export type MissionType =
  | "manual"
  | "polygon_grid"
  | "crosshatch_grid"
  | "corridor"
  | "poi_orbit"
  | "oblique_scan"
  | "repeatable_monitoring";

export type ToolMode = "pan" | "polygon" | "line" | "poi" | "orbit" | "measure";

export type UiMode = "beginner" | "standard" | "expert";
export type SheetMode = "collapsed" | "half" | "full" | "custom";
export type SheetPin = "bottom" | "left" | "right";
export type Basemap = "satellite" | "hybrid" | "streets" | "topographic" | "offline";
export type CaptureMode = "orthomosaic" | "video" | "none" | "expert";
export type CaptureMethod = "interval" | "waypoint" | "simulate";
export type ObstacleAvoidanceMode = "bypass" | "brake" | "off";
export type ExportPackageOption = "kmz" | "instructions" | "audit";

export interface Point {
  lat: number;
  lon: number;
  alt_m?: number;
}

export interface Waypoint {
  point: Point;
  altitude_m: number;
  speed_mps: number;
  gimbal_pitch_deg: number;
  heading_mode: "followWayline" | "towardPOI" | "fixed";
  heading_deg?: number;
  poi?: Point;
  photo: boolean;
  risky: boolean;
}

export interface CameraSpec {
  name: string;
  image_width_px: number;
  image_height_px: number;
  sensor_width_mm: number;
  sensor_height_mm: number;
  focal_length_mm: number;
  provenance: string;
}

export interface CompatibilityProfile {
  profile_name: string;
  aircraft_name: string;
  dji_fly_version?: string | null;
  verified: boolean;
  field_tested: boolean;
  max_waypoints: number;
  min_speed_mps: number;
  max_speed_mps: number;
  min_altitude_m: number;
  max_regulatory_altitude_m: number;
  max_mission_distance_m: number;
  nominal_flight_time_min: number;
  min_battery_reserve_percent: number;
  camera?: CameraSpec | null;
  action_support: Record<string, boolean>;
  action_support_status?: Record<string, string>;
  wpml_namespace?: string;
  action_schema?: Record<string, any>;
  safety_support?: Record<string, any>;
  observed_fields: Record<string, string>;
  verified_sample_hashes: string[];
  notes: string[];
}

export interface MissionSettings {
  name: string;
  mission_type: MissionType;
  altitude_m: number;
  speed_mps: number;
  takeoff_security_height_m: number;
  rth_height_m: number;
  finish_action: "goHome" | "noAction" | "autoLand" | string;
  rc_lost_action: "goBack" | "landing" | "hover" | string;
  height_mode: "relativeToStartPoint" | string;
  min_safe_altitude_m: number;
  max_regulatory_altitude_m: number;
  frontal_overlap: number;
  side_overlap: number;
  gimbal_pitch_deg: number;
  grid_angle_deg: number;
  corridor_width_m: number;
  orbit_radius_m: number;
  capture_mode: CaptureMode;
  capture_method: CaptureMethod;
  photo_interval_sec: number;
  photo_spacing_m: number | null;
  photo_action_strategy: "manual_interval" | "wpml_stop_and_shoot" | "segmented_wpml_stop_and_shoot" | "blocked_too_many" | "simulation_only" | string;
  hover_before_photo_sec: number;
  obstacle_avoidance_mode: ObstacleAvoidanceMode;
  obstacle_avoidance_confirmed: boolean;
  obstacle_avoidance_encoded: boolean;
  obstacle_avoidance_source: string;
  trigger_mode: "waypoint" | "interval";
  manual_interval_required: boolean;
  field_tested: boolean;
  pilot_notes: string;
  battery_capacity_min: number;
  wind_risk: "low" | "moderate" | "high";
}

export interface PhotogrammetryStats {
  gsd_cm_px: number | null;
  footprint_width_m: number | null;
  footprint_height_m: number | null;
  line_spacing_m: number | null;
  trigger_spacing_m: number | null;
  capture_spacing_m: number | null;
  capture_interval_sec: number | null;
  memory_estimate_mb: number;
  overlap_quality: "good" | "warn" | "bad";
  estimated_image_count: number;
  estimated_flight_time_min: number;
  estimated_distance_m: number;
  battery_segments: number;
  battery_margin_percent: number;
}

export interface MissionPlan {
  settings: MissionSettings;
  waypoints: Waypoint[];
  polygon: Point[];
  centerline: Point[];
  poi: Point | null;
  stats: PhotogrammetryStats | null;
  source: string;
}

export type IssueSeverity = "error" | "warning" | "info";
export type IssueCategory = "blocking" | "pilot_review" | "ready";

export interface ValidationIssue {
  severity: IssueSeverity;
  category?: IssueCategory;
  code: string;
  message: string;
  acknowledgement_id?: string | null;
  reviewed?: boolean;
  solution?: string | null;
  consequence?: string | null;
  field?: string | null;
  waypoint_index?: number | null;
}

export interface ValidationReport {
  ok: boolean;
  issues: ValidationIssue[];
  dangerous_assumptions: string[];
  stats: PhotogrammetryStats | null;
}

export interface PlaceholderReport {
  filename: string;
  sha256: string;
  has_template: boolean;
  has_waylines: boolean;
  entries: string[];
  values: Record<string, string[]>;
  classification: Record<string, string>;
}

export interface WaypointDirectoryState {
  complete: boolean;
  missing: string[];
  next_action: string;
}

export interface WaypointDirectoryReport {
  clean_room_notice: string;
  summary: {
    root_label: string;
    file_count: number;
    kmz_count: number;
    capability_file_count: number;
    metadata_file_count: number;
    saved_mission_count: number;
    valid_placeholder_count: number;
    duplicate_hash_group_count: number;
  };
  plain_language: string[];
  capabilities: Array<Record<string, any>>;
  kmz_files: Array<Record<string, any>>;
  saved_missions: Array<Record<string, any>>;
  field_catalog: Record<string, Record<string, any>>;
  derived_limits: Record<string, any>;
  compatibility: {
    score: number;
    level: "high" | "medium" | "low" | string;
    profile_verified: boolean;
    export_ready: boolean;
    blockers: string[];
    warnings: string[];
  };
  states: {
    folder_analyzed: WaypointDirectoryState;
    profile_verified: WaypointDirectoryState;
    export_ready: WaypointDirectoryState;
  };
  placeholder?: PlaceholderReport | null;
  profile?: CompatibilityProfile | null;
  tutorials: Record<string, { title: string; steps: string[] }>;
}

export interface PilotAcknowledgement {
  id: string;
  decision: "reviewed" | "accepted-risk" | "checked-in-dji-fly" | "pilot-authority";
  label: string;
  detail: string;
  created_at: string;
}

export interface DjiFlyInstallToolState {
  waypointRoot: string;
  selectedPlaceholder: string;
  scanReport: Record<string, any> | null;
  dryRunReport: Record<string, any> | null;
  lastInstallReport: Record<string, any> | null;
}

export type DrawingKind = "polygon" | "line" | "poi" | "rectangle" | "circle" | "freehand" | null;

export interface DrawingState {
  kind: DrawingKind;
  finished: boolean;
}

export interface MissionState {
  version: 1;
  activeStep: number;
  missionType: MissionType;
  toolMode: ToolMode;
  polygon: Point[];
  centerline: Point[];
  manualPoints: Point[];
  poi: Point | null;
  selectedVertex: { collection: "polygon" | "centerline" | "manual"; index: number } | null;
  settings: MissionSettings;
  camera: CameraSpec;
  profile: CompatibilityProfile | null;
  placeholder: PlaceholderReport | null;
  waypointReport: WaypointDirectoryReport | null;
  installTool: DjiFlyInstallToolState;
  acknowledgements: Record<string, PilotAcknowledgement>;
  exportPackage: ExportPackageOption;
  pilotAuthorityConfirmed: boolean;
  preflight: Record<string, boolean>;
  allowOnlineGeocoder: boolean;
  basemap: Basemap;
  preferredBasemap: Basemap;
  theme: "dark" | "light";
  uiMode: UiMode;
  sheetMode: SheetMode;
  sheetCustomHeight: number | null;
  sheetCustomWidth: number | null;
  sheetPin: SheetPin;
  drawing: DrawingState;
  gridGenerated: boolean;
  firstRunDismissed: boolean;
  onlineLimitedNotice: boolean;
}
