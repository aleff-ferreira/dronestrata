const taskModes = {
  mission: { label: "Mission Only", steps: ["design_flight", "load_into_dji_fly"] },
  mapping: { label: "Orthomosaic Only", steps: ["import_photos", "build_map", "inspect_results", "export_package"] },
  full: { label: "Full Workflow", steps: ["design_flight", "load_into_dji_fly", "import_photos", "build_map", "inspect_results", "export_package"] }
};

// Stable product language retained for route-taxonomy checks and assistive labels.
const UI_COPY = {
  import: "Import Photos",
  capture: "Compare against a planned mission",
  captureOptional: "This is optional",
  proceed: "Proceed to Build Map",
  reference: "Use reference photos",
  survey: "Use survey",
  block: "Use block",
  pause: "Pause or battery swap recognized"
};

const $ = (id) => document.getElementById(id);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const state = {
  sessionToken: "",
  activeView: "map",
  project: null,
  recentProjects: [],
  projectStatus: null,
  runs: [],
  map: null,
  liveMap: null,
  dependencies: null,
  mission: null,
  inspection: null,
  suggestion: null,
  plan: null,
  preflight: null,
  overrides: {},
  acknowledgements: [],
  capture: null,
  captureOverrideDirty: false,
  djiPreview: null,
  djiPreviewTimer: null,
  djiMissionIdentity: "",
  djiRollback: null,
  baselineByRun: new Map(),
  baselinePending: new Set(),
  selectedRunId: null,
  dependencyJob: null,
  dependencyPollTimer: null,
  uploadRequest: null,
  busy: new Set(),
  busyStartedAt: new Map(),
  busyUiTimer: null,
  restartMode: null,
  operationFeedback: null,
  picker: { kind: "photos", target: "photosDir", path: "", parent: "", selected: "" },
  pollTimer: null,
  eventSource: null,
  pollSequence: 0,
  mapActivityJobId: "",
  mapActivitySignature: "",
  lastEngineActivityAt: 0,
  lastMapResponseAt: 0,
  mapTransportHealthy: null,
  mapSnapshotOrder: new Map(),
  progressEnvelope: new Map(),
  previewBlobUrls: new Map(),
  previewIntegrityFailures: new Set(),
  diagnoses: new Map(),
  diagnosisPending: new Set(),
  diagnosisErrors: new Map()
};

const MAP_QUIET_NOTICE_MS = 2 * 60 * 1000;
const MAP_STALL_REVIEW_MS = 10 * 60 * 1000;

let lastCaptureAnalysis = null;

const stageDefinitions = [
  ["prepare_dataset", "Prepare"],
  ["match_photos", "Match"],
  ["solve_cameras", "Orient"],
  ["georeference", "Reference"],
  ["build_surface", "Surface"],
  ["build_orthomosaic", "Mosaic"],
  ["inspect_outputs", "Validate"]
];

const qaLabels = {
  valid_rgb_fraction_within_expected_footprint: "Valid map inside survey",
  internal_nodata_fraction: "Missing inside survey",
  low_valid_density_fraction: "Sparse-validity area",
  largest_internal_hole_area_m2: "Largest interior gap",
  coverage_within_footprint_union: "Source-footprint coverage",
  coverage_of_canvas: "Canvas coverage",
  largest_fragment_fraction: "Largest connected area",
  dsm_raw_fill_fraction: "Direct surface support",
  dsm_bounded_support_fraction: "Direct + bounded surface",
  registration_ratio: "Photos registered",
  local_displacement_p90_m: "Local displacement p90",
  seam_visibility_ratio: "Seam visibility",
  sharpness_laplacian_var: "Sharpness",
  mean_overlap_where_valid: "Mean source overlap",
  occlusion_rejected_px: "Occlusions rejected"
};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  })[character]);
}

function icon(name) {
  return `<svg aria-hidden="true"><use href="#i-${escapeHtml(name)}"></use></svg>`;
}

function formatBytes(bytes) {
  const value = Number(bytes);
  if (!Number.isFinite(value) || value < 0) return "-";
  if (value < 1024) return `${value} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let scaled = value;
  let index = -1;
  do {
    scaled /= 1024;
    index += 1;
  } while (scaled >= 1024 && index < units.length - 1);
  return `${scaled.toFixed(scaled >= 10 ? 1 : 2)} ${units[index]}`;
}

function formatDuration(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return "-";
  if (value < 60) return `${Math.max(1, Math.round(value))} sec`;
  if (value < 5400) return `${Math.round(value / 60)} min`;
  return `${(value / 3600).toFixed(value < 36000 ? 1 : 0)} hr`;
}

function formatDate(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit"
  }).format(date);
}

function userFacingRunMessage(message) {
  const raw = String(message || "").trim();
  if (!raw.includes("[insufficient_3d_controls]")) return raw;
  const requiredMatch = raw.match(/At least\s+(\d+)\s+registered photos/i);
  const threshold = requiredMatch ? `fewer than ${requiredMatch[1]}` : "too few";
  return `Your source photos may already have complete GPS. COLMAP visually registered ${threshold} GPS-tagged photos into one 3D reconstruction, so DroneStrata safely withheld the map instead of placing it incorrectly. This is a photo-matching issue, not proof of missing GPS.`;
}

function formatMetric(key, value) {
  if (value === null || value === undefined) return "Not measured";
  if (Array.isArray(value)) return value.map((item) => Number(item).toFixed(0)).join(" / ");
  if (typeof value === "string") return value;
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return String(value);
  if ([
    "valid_rgb_fraction_within_expected_footprint",
    "internal_nodata_fraction",
    "low_valid_density_fraction",
    "coverage_within_footprint_union",
    "coverage_of_canvas",
    "largest_fragment_fraction",
    "dsm_raw_fill_fraction",
    "dsm_bounded_support_fraction",
    "registration_ratio"
  ].includes(key)) {
    return `${(numeric * 100).toFixed(1)}%`;
  }
  if (key === "largest_internal_hole_area_m2") return `${numeric.toLocaleString(undefined, { maximumFractionDigits: 1 })} m2`;
  if (key === "local_displacement_p90_m") return `${numeric.toFixed(2)} m`;
  if (key === "seam_visibility_ratio") return numeric.toFixed(2);
  if (key === "mean_overlap_where_valid") return `${numeric.toFixed(1)} views`;
  return numeric >= 100 ? numeric.toFixed(0) : numeric.toFixed(2).replace(/\.00$/, "");
}

function metricCard(label, value, tone = "") {
  return `<div class="metric ${escapeHtml(tone)}"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value ?? "-")}</strong></div>`;
}

function hexDigest(bytes) {
  return Array.from(new Uint8Array(bytes), (value) => value.toString(16).padStart(2, "0")).join("");
}

function withholdPreview(container, digest, title, detail) {
  state.previewIntegrityFailures.add(digest);
  if (!container.isConnected) return;
  container.innerHTML = `<div class="previewPlaceholder">${icon("alert")}<strong>${escapeHtml(title)}</strong><span>${escapeHtml(detail)}</span></div>`;
}

async function verifyDecodedPreview(image, renderContract) {
  const dimensions = Array.isArray(renderContract.dimensions_px) ? renderContract.dimensions_px : [];
  if (dimensions.length !== 2 || image.naturalWidth !== dimensions[0] || image.naturalHeight !== dimensions[1]) {
    throw new Error("Decoded preview dimensions do not match the accepted raster render");
  }
  const expectedPixelDigest = String(renderContract.rgba_pixel_sha256 || "");
  if (!/^[0-9a-f]{64}$/.test(expectedPixelDigest) || renderContract.mode !== "RGBA") {
    throw new Error("Accepted preview render evidence is incomplete");
  }
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Browser preview decoding is unavailable");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const actualPixelDigest = hexDigest(await window.crypto.subtle.digest(
    "SHA-256",
    rgba.buffer.slice(rgba.byteOffset, rgba.byteOffset + rgba.byteLength)
  ));
  if (actualPixelDigest !== expectedPixelDigest) {
    throw new Error("Browser-decoded RGBA pixels do not match the accepted raster render");
  }
}

async function showVerifiedPreview(container, image, sourceUrl, expectedDigest, renderContract) {
  try {
    if (!window.crypto || !window.crypto.subtle) throw new Error("Browser SHA-256 verification is unavailable");
    let blobUrl = state.previewBlobUrls.get(expectedDigest);
    if (!blobUrl) {
      const response = await fetch(sourceUrl, { cache: "no-store", credentials: "same-origin" });
      if (!response.ok) throw new Error(`Preview delivery returned HTTP ${response.status}`);
      const bytes = await response.arrayBuffer();
      const actualDigest = hexDigest(await window.crypto.subtle.digest("SHA-256", bytes));
      if (actualDigest !== expectedDigest) throw new Error("Preview bytes do not match the accepted run manifest");
      blobUrl = URL.createObjectURL(new Blob([bytes], { type: response.headers.get("Content-Type") || "image/png" }));
      state.previewBlobUrls.set(expectedDigest, blobUrl);
      while (state.previewBlobUrls.size > 3) {
        const [oldestDigest, oldestUrl] = state.previewBlobUrls.entries().next().value;
        state.previewBlobUrls.delete(oldestDigest);
        URL.revokeObjectURL(oldestUrl);
      }
    }
    if (!image.isConnected || image.dataset.contentSha256 !== expectedDigest) return;
    image.addEventListener("load", async () => {
      try {
        await verifyDecodedPreview(image, renderContract);
        if (!image.isConnected) return;
        image.hidden = false;
        container.querySelector(".previewPlaceholder")?.remove();
      } catch (error) {
        withholdPreview(
          container,
          expectedDigest,
          "Preview integrity check failed",
          `${error.message || error}. The accepted GeoTIFF remains available; this preview was withheld.`
        );
      }
    }, { once: true });
    image.addEventListener("error", () => {
      withholdPreview(
        container,
        expectedDigest,
        "Preview decode failed",
        "The accepted GeoTIFF remains available; this preview was withheld."
      );
    }, { once: true });
    image.src = blobUrl;
  } catch (error) {
    if (container.isConnected && container.contains(image)) {
      withholdPreview(
        container,
        expectedDigest,
        "Preview integrity failed",
        error.message || "The preview could not be verified."
      );
    }
  }
}

function qaMetricTone(key, value) {
  if (!Number.isFinite(value)) return "";
  if (["valid_rgb_fraction_within_expected_footprint", "coverage_within_footprint_union", "largest_fragment_fraction", "registration_ratio"].includes(key)) {
    return value >= .98 ? "ok" : value >= .90 ? "warn" : "bad";
  }
  if (key === "internal_nodata_fraction") return value <= .005 ? "ok" : value <= .02 ? "warn" : "bad";
  if (key === "low_valid_density_fraction") return value <= .002 ? "ok" : value <= .01 ? "warn" : "bad";
  if (key === "dsm_bounded_support_fraction") return value >= .98 ? "ok" : value >= .95 ? "warn" : "bad";
  if (key === "local_displacement_p90_m") return value <= .25 ? "ok" : value <= .75 ? "warn" : "bad";
  return "";
}

function setBadge(element, label, tone = "neutral") {
  if (!element) return;
  element.textContent = label;
  element.className = `stateBadge ${tone}`;
}

function toast(title, detail = "", tone = "info", timeout = 5000) {
  const region = $("toastRegion");
  const item = document.createElement("div");
  item.className = `toast ${tone}`;
  const iconName = tone === "success" ? "check" : tone === "error" || tone === "warning" ? "alert" : "info";
  item.innerHTML = `${icon(iconName)}<div><strong>${escapeHtml(title)}</strong>${detail ? `<span>${escapeHtml(detail)}</span>` : ""}</div><button type="button" aria-label="Dismiss">${icon("close")}</button>`;
  item.querySelector("button").addEventListener("click", () => item.remove());
  region.replaceChildren(item);
  if (timeout) window.setTimeout(() => item.remove(), timeout);
}

function setConnection(mode, label) {
  const element = $("connectionState");
  element.className = `connectionState ${mode}`;
  element.querySelector("strong").textContent = label;
}

class ApiError extends Error {
  constructor(message, status, payload) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
}

async function api(path, body, options = {}) {
  const headers = { Accept: options.responseType === "blob" ? "*/*" : "application/json" };
  if (state.sessionToken) headers["X-DroneStrata-Token"] = state.sessionToken;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const timeoutMs = Math.max(0, Number(options.timeoutMs || 0));
  const timeoutController = timeoutMs && "AbortController" in window ? new AbortController() : null;
  const timeoutId = timeoutController ? window.setTimeout(() => timeoutController.abort(), timeoutMs) : null;
  try {
    const response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers,
      credentials: "same-origin",
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: options.signal || (timeoutController && timeoutController.signal) || undefined
    });
    if (!response.ok) {
      const error = await response.json().catch(async () => ({ error: (await response.text().catch(() => "")) || response.statusText }));
      throw new ApiError(error.error || error.message || response.statusText || `Request failed (${response.status})`, response.status, error);
    }
    if (options.responseType === "blob") {
      const disposition = response.headers.get("Content-Disposition") || "";
      const utfMatch = disposition.match(/filename\*=UTF-8''([^;]+)/i);
      const plainMatch = disposition.match(/filename="?([^";]+)"?/i);
      const filename = decodeURIComponent((utfMatch && utfMatch[1]) || (plainMatch && plainMatch[1]) || options.filename || "dronestrata-download");
      return { blob: await response.blob(), filename };
    }
    return response.json();
  } catch (error) {
    if (timeoutController && timeoutController.signal.aborted) {
      throw new Error(`The local DroneStrata service did not answer within ${formatDuration(timeoutMs / 1000)}.`);
    }
    throw error;
  } finally {
    if (timeoutId !== null) window.clearTimeout(timeoutId);
  }
}

function apiFormWithProgress(path, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    state.uploadRequest = request;
    request.open("POST", path);
    request.responseType = "json";
    if (state.sessionToken) request.setRequestHeader("X-DroneStrata-Token", state.sessionToken);
    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded, event.total);
    });
    request.addEventListener("load", () => {
      const payload = request.response || {};
      if (state.uploadRequest === request) state.uploadRequest = null;
      if (request.status >= 200 && request.status < 300) resolve(payload);
      else reject(new Error(payload.error || request.statusText || "Upload failed"));
    });
    request.addEventListener("error", () => { if (state.uploadRequest === request) state.uploadRequest = null; reject(new Error("Upload connection failed")); });
    request.addEventListener("abort", () => { if (state.uploadRequest === request) state.uploadRequest = null; reject(new Error("Upload cancelled")); });
    request.send(formData);
  });
}

function downloadBlob(result) {
  const url = URL.createObjectURL(result.blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = result.filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setBusy(key, active) {
  if (active) {
    if (!state.busy.has(key)) {
      state.busyStartedAt.set(key, Date.now());
      state.operationFeedback = null;
    }
    state.busy.add(key);
  } else {
    state.busy.delete(key);
    state.busyStartedAt.delete(key);
  }
  const inspectBusy = state.busy.has("inspect") || state.busy.has("upload");
  $("inspectPhotos").disabled = inspectBusy;
  $("browsePhotosButton").disabled = state.busy.has("upload");
  $("uploadFolderButton").disabled = state.busy.has("upload");
  $("uploadFilesButton").disabled = state.busy.has("upload");
  renderWorkspaceMutations();
  renderBuildAvailability();
}

function renderWorkspaceMutations() {
  const running = isBuildRunning();
  const blocked = running || ["upload", "inspect", "start", "retry", "project"].some((key) => state.busy.has(key));
  ["inspectPhotos", "browsePhotosButton", "uploadFolderButton", "uploadFilesButton", "newProjectButton", "projectIdentity"].forEach((id) => {
    $(id).disabled = blocked;
  });
  $("photosDir").disabled = blocked;
  $("photoFolderUpload").disabled = blocked;
  $("photoFilesUpload").disabled = blocked;
  $("datasetDrop").setAttribute("aria-disabled", blocked ? "true" : "false");
  $("datasetDrop").tabIndex = blocked ? -1 : 0;
  $("newProjectButton").title = running ? "Stop the current build before starting another project" : "New project";
  $("projectIdentity").title = running ? "Stop the current build before changing project" : "Start a new project";
  $$("[data-subset-first]", $("surveyChoices")).forEach((button) => { button.disabled = blocked; });
  $$(".openProjectButton", $("recentProjectsList")).forEach((button) => { button.disabled = blocked || button.dataset.current === "true"; });
  ["retryButton", "resumeButton", "failureRetryButton", "failureGenericResumeButton", "failureResumeButton"].forEach((id) => {
    const button = $(id);
    if (button && !button.hidden) button.disabled = blocked;
  });
  $$(".retryRunButton, .resumeRunButton", $("runHistory")).forEach((button) => { button.disabled = blocked; });
  $("projectSubmit").disabled = blocked;
}

function isBuildRunning() {
  return Boolean((state.liveMap && state.liveMap.running) || (state.map && state.map.running));
}

function photoInputLocked() {
  if ($("datasetDrop").getAttribute("aria-disabled") !== "true") return false;
  toast(
    isBuildRunning() ? "Photo set is locked" : "Photo input is busy",
    isBuildRunning() ? "Stop the current build before choosing different photos." : "Wait for the current local photo operation to finish.",
    "warning"
  );
  return true;
}

function showActivity(title, percent, detail, tone = "") {
  state.operationFeedback = { title, detail: detail || "" };
  const panel = $("photoActivity");
  panel.hidden = false;
  panel.className = `activityPanel ${tone}`;
  $("activityTitle").textContent = title;
  $("activityPercent").textContent = Number.isFinite(percent) ? `${Math.round(percent)}%` : "";
  $("activityDetail").textContent = detail || "";
  const fill = $("activityProgress");
  fill.className = `progressFill${Number.isFinite(percent) ? "" : " indeterminate"}`;
  fill.style.width = Number.isFinite(percent) ? `${Math.max(0, Math.min(100, percent))}%` : "35%";
  const track = $("activityProgressTrack");
  if (Number.isFinite(percent)) {
    track.setAttribute("aria-valuenow", String(Math.round(percent)));
    track.removeAttribute("aria-valuetext");
  } else {
    track.removeAttribute("aria-valuenow");
    track.setAttribute("aria-valuetext", title);
  }
  renderBuildAvailability();
}

function hideActivity(delay = 900) {
  window.setTimeout(() => {
    if (!state.busy.has("upload") && !state.busy.has("inspect")) $("photoActivity").hidden = true;
  }, delay);
}

async function bootstrapSession() {
  const query = new URLSearchParams(window.location.search);
  const pairingToken = query.get("token") || "";
  const endpoint = pairingToken ? `/api/session?token=${encodeURIComponent(pairingToken)}` : "/api/session";
  const response = await fetch(endpoint, { credentials: "same-origin", headers: { Accept: "application/json" } });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || "This browser is not paired with the local dronestrata server.");
  }
  const session = await response.json();
  state.sessionToken = String(session.token || "");
  if (pairingToken) {
    const clean = new URL(window.location.href);
    clean.searchParams.delete("token");
    window.history.replaceState({}, "", clean.pathname + clean.search + clean.hash);
  }
  setConnection("online", session.loopback ? "Local session" : "Paired session");
}

async function bootstrap() {
  bindEvents();
  renderStageTrack("ready");
  try {
    await bootstrapSession();
    const results = await Promise.allSettled([
      api("/api/projects/current"),
      api("/api/runs/history"),
      api("/api/map/status"),
      api("/api/dependencies/status"),
      api("/api/project/status"),
      api("/api/project/mission"),
      api("/api/projects")
    ]);
    if (results[0].status === "fulfilled") hydrateProject(results[0].value.project);
    if (results[1].status === "fulfilled") state.runs = results[1].value.runs || [];
    if (results[2].status === "fulfilled") {
      state.map = state.liveMap = results[2].value;
      recordMapTransport(true);
    }
    if (results[3].status === "fulfilled") hydrateDependencies(results[3].value);
    if (results[4].status === "fulfilled") state.projectStatus = results[4].value;
    if (results[5].status === "fulfilled") state.mission = results[5].value;
    if (results[6].status === "fulfilled") state.recentProjects = results[6].value.projects || [];
    state.map = state.liveMap = sanitizeMapForProject(state.liveMap, state.runs);
    renderAll();
    if (state.inspection && !inspectionBlockers().length) {
      setBusy("project", true);
      try {
        await refreshPlanEvidence({ bootstrap: true });
      } catch (_) {
        // The hydrated project remains usable when optional plan evidence is unavailable.
      } finally {
        setBusy("project", false);
        renderAll();
      }
    }
    startEventStream();
    scheduleMapPoll(isBuildRunning() ? 1400 : 12000);
  } catch (error) {
    setConnection("offline", "Pairing required");
    toast("Connection blocked", error.message, "error", 0);
    $("buildMapButton").disabled = true;
  }
}

function hydrateProject(project) {
  const projectChanged = Boolean(state.project && project && state.project.project_id !== project.project_id);
  state.project = project || null;
  if (projectChanged) {
    state.selectedRunId = null;
    state.inspection = null;
    state.suggestion = null;
    state.plan = null;
    state.preflight = null;
    state.capture = null;
    state.captureOverrideDirty = false;
    $("photosDir").value = "";
  }
  if (!state.selectedRunId && project && project.active_run_id) state.selectedRunId = project.active_run_id;
  const dataset = project && project.dataset;
  if (dataset) {
    $("photosDir").value = dataset.path || "";
    state.inspection = dataset.inspection || state.inspection;
    state.preflight = dataset.preflight || state.preflight;
  }
  state.suggestion = (project && project.suggestion) || (projectChanged ? null : state.suggestion);
  const configuration = (project && project.configuration) || {};
  state.overrides = { ...(configuration.overrides || {}) };
  const key = state.overrides.accuracy_plan_id;
  $("accuracyPlanStatus").textContent = key ? `Frozen plan ${key.slice(0, 12)}` : "";
  $("accuracyClear").hidden = !key;
  state.acknowledgements = Array.isArray(configuration.acknowledgements) ? configuration.acknowledgements.slice() : [];
}

function sanitizeMapForProject(map, runs) {
  if (!map || map.running || !map.job_id || (runs || []).some((run) => run.run_id === map.job_id)) return map;
  return { running: false, status: "idle", product_status: "not_published", progress: { percent: 0 }, events: [] };
}

function hydrateDependencies(dependencies) {
  state.dependencies = dependencies || null;
  const active = dependencies && (dependencies.active_install || dependencies.install_job);
  const job = active ? dependencyJobFromResponse(active) : null;
  if (job && dependencyJobIsRunning(job)) {
    state.dependencyJob = { ...job, startedAtClient: Date.parse(job.started_at || "") || Date.now() };
    scheduleDependencyPoll(1000);
  } else {
    window.clearTimeout(state.dependencyPollTimer);
    state.dependencyJob = null;
  }
}

function renderAll() {
  renderProject();
  renderDataset();
  renderStoragePreflight();
  renderDependencies();
  renderPlan();
  renderMapStatus(state.map || {});
  renderMission();
  renderCapture();
  renderRunHistory();
  renderBuildAvailability();
}

function renderProject() {
  const project = state.project || {};
  $("projectName").textContent = project.name || "Mapping project";
  $("projectEyebrow").textContent = project.project_id ? "Current project" : "Local workspace";
  $("saveState").textContent = project.updated_at ? `Saved ${formatDate(project.updated_at)}` : "Local";
  const count = state.runs.length;
  $("runCount").hidden = count === 0;
  $("runCount").textContent = String(count);
}

function qualitySignal(label, value, detail, tone = "") {
  return `<div class="qualitySignal ${escapeHtml(tone)}"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong><small>${escapeHtml(detail)}</small></div>`;
}

function renderPhotoQuality(inspection) {
  const quality = inspection && inspection.photo_quality;
  const panel = $("qualityReadiness");
  if (!quality || !quality.summary) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const summary = quality.summary || {};
  const coverage = quality.coverage || {};
  const altitude = quality.altitude || {};
  const findings = Array.isArray(quality.findings) ? quality.findings : [];
  const excluded = Number(summary.recommended_exclusion_count || 0);
  const readable = Number(summary.readable_count || 0);
  const usable = Number(summary.usable_count ?? readable);
  const status = String(quality.status || "unavailable");
  const presentations = {
    ready: ["Ready", "ok", "All measured pre-build checks passed."],
    ready_with_adaptations: ["Ready with cleanup", "warn", `${usable} of ${readable} readable photos form the conservative build set.`],
    needs_review: ["Review recommended", "warn", `${usable} of ${readable} photos remain usable, with measured risks listed below.`],
    blocked: ["Recapture required", "bad", "This photo set does not contain enough distinct, usable viewpoints for a defensible reconstruction."],
    unavailable: ["Checks incomplete", "warn", "Basic inspection passed, but detailed image measurements did not finish."]
  };
  const [label, tone, lead] = presentations[status] || presentations.unavailable;
  panel.dataset.tone = tone;
  setBadge($("qualityReadinessBadge"), label, tone);
  $("qualityReadinessIcon").querySelector("use").setAttribute("href", tone === "ok" ? "#i-check" : "#i-alert");
  const cleanup = excluded
    ? ` ${excluded} redundant or severely degraded frame${excluded === 1 ? " is" : "s are"} excluded only where retained neighbors preserve coverage.`
    : " No photo is being removed automatically.";
  $("qualityReadinessSummary").textContent = `${lead}${cleanup}`;

  const overlap = Number(coverage.predicted_median_overlap);
  const overlapValue = Number.isFinite(overlap) ? `${Math.round(overlap * 100)}% predicted` : "Measured in alignment";
  const overlapDetail = Number(coverage.gap_count || 0)
    ? `${coverage.gap_count} path gap${Number(coverage.gap_count) === 1 ? "" : "s"}`
    : coverage.status === "good" ? "GPS footprint connected" : "GPS footprint unavailable";
  const blurCount = Number(summary.severe_blur_count || 0);
  const exposureCount = Number(summary.exposure_issue_count || 0);
  const duplicateCount = Number(summary.exact_duplicate_count || 0);
  const altitudeMedian = Number(altitude.median_m);
  $("qualitySignals").innerHTML = [
    qualitySignal("Sharpness", blurCount ? `${blurCount} severe` : "No severe outliers", "Flight-relative measurement", blurCount ? "warn" : "ok"),
    qualitySignal("Exposure", exposureCount ? `${exposureCount} flagged` : "Within range", "Clipped shadows and highlights", exposureCount ? "warn" : "ok"),
    qualitySignal("Repeated frames", duplicateCount ? `${duplicateCount} exact` : "None exact", "Byte-verified", duplicateCount ? "warn" : "ok"),
    qualitySignal("Coverage", overlapValue, overlapDetail, coverage.status === "weak" ? "warn" : "info"),
    qualitySignal("Flight height", Number.isFinite(altitudeMedian) ? `${altitudeMedian.toFixed(1)} m` : "Not available", altitude.reference === "dji_xmp_relative_to_takeoff" ? "DJI relative altitude" : "Not used as AGL", Number(altitude.outlier_count || 0) ? "warn" : "")
  ].join("");

  $("qualityFindings").innerHTML = findings.length ? findings.map((finding) => {
    const severity = ["error", "warning", "info"].includes(finding.severity) ? finding.severity : "info";
    const files = Array.isArray(finding.files) ? finding.files : [];
    const fileText = files.length ? `<div class="qualityFiles">${escapeHtml(files.slice(0, 8).join(", "))}${files.length > 8 ? ` +${files.length - 8} more` : ""}</div>` : "";
    return `<details class="qualityFinding ${severity}" ${severity === "error" ? "open" : ""}><summary><span><strong>${escapeHtml(finding.title || humanize(finding.code))}</strong> · ${escapeHtml(finding.message || "Measured condition")}</span><small>${escapeHtml(severity)}</small></summary><div class="qualityFindingBody"><strong>Next action</strong>${escapeHtml(finding.recommended_action || "Review the affected images before building.")}${fileText}</div></details>`;
  }).join("") : `<div class="qualityNextValidation">No pre-build defect outliers were measured.</div>`;
  $("qualityNextValidation").textContent = "Alignment will measure tie-point overlap and camera geometry. Dense QA will then map interpolation and multiview disagreement; absolute accuracy remains GNSS-estimated until validated by control or checkpoints.";
}

function renderDataset() {
  const inspection = state.inspection;
  if (!inspection) {
    const selectedPath = $("photosDir").value.trim();
    $("datasetEvidence").hidden = true;
    $("preflightBand").hidden = true;
    $("datasetLead").textContent = selectedPath || "No folder selected";
    $("datasetLead").title = selectedPath;
    setBadge($("datasetStatus"), selectedPath ? "Not inspected" : "Not selected", "neutral");
    $("qualityReadiness").hidden = true;
    updateWorkflow("photos");
    return;
  }
  $("datasetEvidence").hidden = false;
  $("preflightBand").hidden = false;
  const imageCount = Number(inspection.image_count || 0);
  const gpsRatio = imageCount ? Number(inspection.gps_count || 0) / imageCount : 0;
  const timeRatio = imageCount ? Number(inspection.datetime_count || 0) / imageCount : 0;
  const texture = inspection.texture_assessment || {};
  const gsd = inspection.gsd_assessment || {};
  const rawCount = Number(inspection.raw_photo_count || (inspection.extensions || {})[".dng"] || (inspection.extensions || {}).dng || 0);
  const structuralBlockers = Array.isArray(inspection.preflight_blockers) ? inspection.preflight_blockers : [];
  const qualityStatus = String((inspection.photo_quality || {}).status || "unavailable");
  const valid = imageCount >= 3 && rawCount === 0 && structuralBlockers.length === 0;
  $("preflightBand").hidden = structuralBlockers.length > 0;
  const datasetLabel = rawCount ? "Conversion required" : structuralBlockers.length ? "Input blocked" : qualityStatus === "needs_review" ? "Review recommended" : valid ? `${imageCount} photos` : "Needs photos";
  setBadge($("datasetStatus"), datasetLabel, !valid ? "bad" : qualityStatus === "needs_review" || qualityStatus === "ready_with_adaptations" ? "warn" : "ok");
  $("datasetLead").textContent = inspection.path || "Selected photo folder";
  $("datasetLead").title = inspection.path || "";
  $("datasetMetrics").innerHTML = [
    metricCard("Photos", imageCount.toLocaleString(), valid ? "ok" : "bad"),
    metricCard("Flight size", formatBytes(inspection.total_size_bytes), "info"),
    metricCard("GPS metadata", `${(gpsRatio * 100).toFixed(0)}%`, gpsRatio >= .65 ? "ok" : gpsRatio >= .5 ? "warn" : "bad"),
    metricCard("Capture time", `${(timeRatio * 100).toFixed(0)}%`, timeRatio >= .65 ? "ok" : "warn"),
    metricCard("Image detail", inspection.mean_megapixels ? `${inspection.mean_megapixels} MP` : "Unknown", ""),
    metricCard("Ground resolution", gsd.estimated_cm_per_pixel ? `${gsd.estimated_cm_per_pixel} cm/px` : "Measured during build", gsd.estimated_cm_per_pixel ? "info" : ""),
    metricCard("Surface texture", humanize(texture.status || "unknown"), ["vegetation_dominant", "repetitive_vegetation"].includes(texture.status) ? "warn" : "ok"),
    metricCard("Flight segments", String((inspection.capture_groups || []).length || (imageCount ? 1 : 0)), (inspection.capture_groups || []).length > 1 ? "warn" : ""),
    ...(rawCount ? [metricCard("DNG conversion", `${rawCount} required`, "bad")] : [])
  ].join("");
  renderPhotoQuality(inspection);
  renderMapDetailChooser();

  const warnings = Array.isArray(inspection.warnings) ? inspection.warnings : [];
  const segment = inspection.segment_assessment || {};
  const notice = $("datasetNotice");
  const noticeText = $("datasetNoticeText");
  const convertedButton = $("chooseConvertedButton");
  const combineButton = $("combineSurveysButton");
  if (rawCount) {
    notice.hidden = false;
    notice.className = "inlineNotice error";
    noticeText.innerHTML = `<strong>Convert DNG photos before building</strong><br>${escapeHtml(`${rawCount} DNG photo${rawCount === 1 ? " is" : "s are"} present. This is a structural input blocker and cannot be overridden. Choose lossless TIFF or high-quality JPEG copies when conversion finishes.`)}`;
    convertedButton.hidden = false;
    combineButton.hidden = true;
  } else if (structuralBlockers.length) {
    const blocker = structuralBlockers[0];
    notice.hidden = false;
    notice.className = "inlineNotice error";
    noticeText.innerHTML = `<strong>Photo set cannot build</strong><br>${escapeHtml(blocker.message || "This input does not meet the structural reconstruction requirements.")}`;
    convertedButton.hidden = true;
    combineButton.hidden = true;
  } else if (warnings.length || segment.message || segment.recommendation === "split_or_review") {
    const pauseRecognized = ["build_together", "review_before_build"].includes(segment.recommendation);
    const separateReview = segment.recommendation === "split_or_review";
    const combined = hasSeparateSurveyAcknowledgement();
    notice.hidden = false;
    notice.className = `inlineNotice ${separateReview ? "warning" : pauseRecognized ? "success" : "warning"}`;
    noticeText.innerHTML = `<strong>${escapeHtml(combined ? "Full-set decision recorded" : pauseRecognized ? UI_COPY.pause : "Separate surveys need a decision")}</strong><br>${escapeHtml(combined ? "This run will use the full photo set with your recorded acknowledgement." : segment.message || warnings[0])}`;
    convertedButton.hidden = true;
    combineButton.hidden = !separateReview || combined;
  } else {
    notice.hidden = true;
    noticeText.textContent = "";
    convertedButton.hidden = true;
    combineButton.hidden = true;
  }
  renderSurveyChoices(inspection);
  updateWorkflow(structuralBlockers.length ? "photos" : isBuildRunning() ? "build" : "preflight");
}

function inspectionBlockers() {
  return Array.isArray((state.inspection || {}).preflight_blockers) ? state.inspection.preflight_blockers : [];
}

function georeferencePreflightReason() {
  const inspection = state.inspection || {};
  const quality = inspection.photo_quality || {};
  const summary = quality.summary || {};
  const georeference = quality.georeference || {};
  const effective = { ...(state.suggestion || {}), ...(state.overrides || {}) };
  if (effective.require_utm === false) return "";
  const mode = String(effective.georef_mode || "none").toLowerCase();
  if (mode === "gcp") {
    return effective.accuracy_plan_id || (effective.gcp_def && effective.gcp_meas) ? "" : "Choose both ground-control files before building a UTM product.";
  }
  if (mode !== "exif") return "Choose complete photo GPS or ground control before building a UTM product.";
  if (summary.complete_3d_gps_count === undefined || summary.complete_3d_gps_count === null) return "";
  const complete = Number(summary.complete_3d_gps_count || 0);
  if (complete < 6) return `Only ${complete} photos have validated latitude, longitude, and absolute altitude; at least 6 are required.`;
  if (georeference.utm_epsg === null && Array.isArray(georeference.utm_epsg_candidates) && georeference.utm_epsg_candidates.length > 1) {
    return "The photo positions cross metric coordinate-system zones; split the survey or use suitable ground control.";
  }
  return "";
}

function separateSurveySignature() {
  const inspection = state.inspection || {};
  const assessment = inspection.segment_assessment || {};
  return String(assessment.signature || assessment.segment_signature || inspection.segment_signature || "");
}

function hasSeparateSurveyAcknowledgement() {
  const signature = separateSurveySignature();
  return Boolean(signature) && state.acknowledgements.some((item) => item && item.code === "combine_separate_surveys" && item.confirmed === true && item.segment_signature === signature);
}

function separateSurveyDecisionRequired() {
  return ((state.inspection || {}).segment_assessment || {}).recommendation === "split_or_review" && !hasSeparateSurveyAcknowledgement();
}

async function acknowledgeSeparateSurveys() {
  const signature = separateSurveySignature();
  if (!signature) {
    toast("Survey identity unavailable", "Inspect the photo set again before choosing the full-set override.", "error", 0);
    return;
  }
  const decision = await confirmWithExactPhrase({
    kicker: "Separate surveys",
    title: "Use the full photo set?",
    detail: "The detected flight groups do not have enough continuity to be combined automatically. A managed survey subset is recommended; you can still use every photo for this run.",
    confirmLabel: "Use full set",
    placeholder: "Why these flight groups belong in one reconstruction",
    requiredPhrase: "USE FULL PHOTO SET"
  });
  if (!decision) return;
  const acknowledgement = {
    code: "combine_separate_surveys",
    confirmed: true,
    decision: "override",
    reason: decision.reason,
    acknowledgement: decision.phrase,
    segment_signature: signature,
    recorded_at: new Date().toISOString()
  };
  const acknowledgements = [...state.acknowledgements.filter((item) => item && item.code !== "combine_separate_surveys"), acknowledgement];
  try {
    const response = await api("/api/projects/current", {
      action: "configure",
      suggested: state.suggestion || {},
      overrides: state.overrides,
      acknowledgements
    });
    state.acknowledgements = acknowledgements;
    hydrateProject(response.project);
    renderDataset();
    renderBuildAvailability();
    toast("Full photo set approved", "The segment identity, decision, and reason are attached to this run.", "warning", 6500);
  } catch (error) {
    toast("Decision not saved", error.message, "error", 0);
  }
}

function renderSurveyChoices(inspection) {
  const candidates = inspection.survey_candidates || [];
  const groups = inspection.capture_groups || [];
  const container = $("surveyChoices");
  if (candidates.length <= 1 && groups.length <= 1) {
    container.hidden = true;
    return;
  }
  const choices = candidates.length > 1 ? candidates : groups;
  container.hidden = false;
  container.innerHTML = `<p>${escapeHtml(candidates.length > 1 ? "Separate surveys detected. Choose a managed subset when these should not build together." : "Capture blocks detected. Keep the full set or isolate one block.")}</p><div class="surveyChoiceList">${choices.map((choice, index) => {
    const first = choice.first_image;
    const last = choice.last_image;
    const count = Number(choice.image_count || 0);
    const prefix = candidates.length > 1 ? UI_COPY.survey : UI_COPY.block;
    const buildable = choice.buildable !== false && count >= 3;
    const blockerDetail = choice.blocker || "At least three overlapping photos are required for a map subset.";
    return `<button type="button" data-subset-first="${escapeHtml(first)}" data-subset-last="${escapeHtml(last)}"${buildable ? "" : ` disabled title="${escapeHtml(blockerDetail)}"`}><strong>${escapeHtml(buildable ? `${prefix} ${index + 1} · ${count} photos` : `Survey ${index + 1} · ${count || "No"} photo${count === 1 ? "" : "s"}`)}</strong>${buildable ? "" : "<span>Not enough overlap</span>"}</button>`;
  }).join("")}</div>`;
  $$('[data-subset-first]:not(:disabled)', container).forEach((button) => button.addEventListener("click", () => createSubset(button.dataset.subsetFirst, button.dataset.subsetLast)));
  renderWorkspaceMutations();
}

async function createSubset(firstImage, lastImage) {
  try {
    setBusy("inspect", true);
    showActivity("Creating photo subset", null, "Linking the selected flight block into managed project storage.");
    const result = await api("/api/photos/subset", {
      photos_dir: $("photosDir").value.trim(),
      first_image: firstImage,
      last_image: lastImage
    });
    $("photosDir").value = result.path;
    await inspectPhotos({ keepActivity: true });
    toast("Photo subset selected", `${result.image_count} photos are ready for preflight.`, "success");
  } catch (error) {
    showActivity("Subset failed", 100, error.message, "error");
    toast("Could not create subset", error.message, "error");
  } finally {
    setBusy("inspect", false);
    hideActivity(1600);
  }
}

function renderDependencies() {
  const dependencies = state.dependencies;
  const panel = $("dependencyBlocker");
  if (!state.inspection) {
    panel.hidden = true;
    return;
  }
  const blocking = dependencyBlockers();
  panel.hidden = blocking.length === 0 && !state.dependencyJob;
  if (!blocking.length && !state.dependencyJob) return;
  $("dependencySummary").textContent = (dependencies && dependencies.summary) || (state.dependencyJob ? "A local engine component is being prepared." : "The local system check is unavailable. Refresh before building.");
  $("dependencyList").innerHTML = blocking.map((item) => {
    const install = item.install || {};
    const canInstall = Boolean(install.requires_approval);
    const installDisabled = Boolean(state.dependencyJob) || isBuildRunning() || state.busy.has("dependency");
    const installLabel = state.dependencyJob && state.dependencyJob.name === item.name ? "Installing" : "Install";
    return `<div class="dependencyItem"><div><strong>${escapeHtml(item.label)}</strong><span>${escapeHtml(item.detail || "Not ready")}</span></div>${canInstall ? `<button class="secondaryButton dependencyInstall" type="button" data-dependency="${escapeHtml(item.name)}"${installDisabled ? " disabled" : ""}>${installLabel}</button>` : `<span>Manual action</span>`}</div>`;
  }).join("");
  $$(".dependencyInstall", $("dependencyList")).forEach((button) => button.addEventListener("click", () => approveDependency(button.dataset.dependency)));
  renderDependencyActivity();
}

function dependencyJobIsRunning(job = state.dependencyJob) {
  return Boolean(job && (job.running || ["queued", "running", "installing", "cancelling", "cancel_requested"].includes(String(job.status || "").toLowerCase())));
}

function dependencyJobFromResponse(response, fallback = {}) {
  const source = (response && (response.job || response.install_job || response.install_status)) || response || {};
  return {
    ...fallback,
    ...source,
    job_id: source.job_id || fallback.job_id,
    name: source.name || source.dependency || fallback.name,
    status: source.status || source.state || fallback.status,
    running: source.running !== undefined ? Boolean(source.running) : Boolean(fallback.running),
    cancel_requested: Boolean((response && response.cancel_requested) || source.cancel_requested || fallback.cancel_requested),
    progress: source.progress || {
      percent: source.progress_pct,
      stage: source.phase || source.status || source.state
    }
  };
}

function dependencyCancellationPending(job = state.dependencyJob) {
  return Boolean(job && (job.cancel_requested
    || ["cancelling", "cancel_requested"].includes(String(job.status || "").toLowerCase())
    || String((job.progress || {}).stage || "").toLowerCase() === "cancelling"));
}

function selectedEngine() {
  const readiness = (state.dependencies || {}).engine_readiness || {};
  return String((state.overrides || {}).engine || (state.suggestion || {}).engine || readiness.recommended_engine || ((((state.projectStatus || {}).environment || {}).hardware || {}).recommended || {}).engine || "micmac").toLowerCase();
}

function dependencyBlockers() {
  const dependencies = state.dependencies;
  if (!dependencies) {
    return [{ name: "system_check", label: "Local system check", status: "unknown", detail: "Readiness could not be verified. Refresh the workspace before starting a build." }];
  }
  const checks = dependencies.checks || [];
  const engine = selectedEngine();
  const readiness = dependencies.engine_readiness || {};
  const engineReadiness = readiness.engines && readiness.engines[engine];
  if (engineReadiness) {
    const declared = [...(readiness.base_blockers || []), ...(engineReadiness.blockers || [])];
    const blockers = declared.map((item) => {
      const name = typeof item === "string" ? item : item.name;
      const check = checks.find((candidate) => candidate.name === name) || {};
      return { ...(typeof item === "string" ? { name } : item), ...check };
    });
    if (!engineReadiness.usable && !blockers.length) {
      blockers.push({ name: engine, label: `${humanize(engine)} engine`, status: engineReadiness.status || "blocked", detail: "The selected engine did not pass its readiness probe." });
    }
    return blockers;
  }
  const required = new Set(["python", "pillow", "exifread"]);
  if (engine === "colmap") required.add("colmap");
  else if (engine === "odm") required.add("odm");
  else {
    required.add("mm3d");
    required.add("make");
  }
  return checks.filter((item) => required.has(item.name) && item.status !== "ok");
}

function storageReport() {
  const preflight = state.preflight || {};
  return preflight.storage || (preflight.code === "low_disk_space" || preflight.code === "storage_ready" ? preflight : null);
}

function storageSignature(report = storageReport()) {
  if (!report) return "";
  if (report.signature) return String(report.signature);
  const basis = report.estimate_basis || {};
  return [report.output_root || "", basis.engine || selectedEngine(), Number(report.free_bytes || 0), Number(report.estimated_working_bytes || 0)].join("|");
}

function hasAcknowledgement(code) {
  return state.acknowledgements.some((item) => {
    if (!item || item.code !== code || !(item.confirmed === true || item.acknowledged === true || ["override", "accepted-risk", "confirmed"].includes(item.decision))) return false;
    return code !== "low_disk_space" || item.storage_signature === storageSignature();
  });
}

function currentAcknowledgements() {
  return state.acknowledgements.filter((item) => item
    && (item.code !== "low_disk_space" || hasAcknowledgement("low_disk_space"))
    && (item.code !== "combine_separate_surveys" || hasSeparateSurveyAcknowledgement()));
}

function renderStoragePreflight() {
  const report = storageReport();
  const panel = $("storageBlocker");
  const acknowledged = hasAcknowledgement("low_disk_space");
  if (!report || report.ok !== false) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const required = formatBytes(report.estimated_working_bytes);
  const free = formatBytes(report.free_bytes);
  const shortfall = formatBytes(report.shortfall_bytes);
  $("storageSummary").textContent = acknowledged
    ? `Risk accepted for this run: ${free} free, ${required} estimated working space.`
    : `${free} free; ${required} estimated working space (${shortfall} below the conservative margin).`;
  $("storageOverrideButton").hidden = acknowledged;
}

async function acknowledgeLowDisk() {
  const report = storageReport() || {};
  const requiredPhrase = `BUILD WITH ${formatBytes(report.free_bytes).toUpperCase()} FREE`;
  const decision = await confirmWithExactPhrase({
    kicker: "Storage risk",
    title: "Build below the storage margin?",
    detail: `${formatBytes(report.free_bytes)} is free and the conservative working-space estimate is ${formatBytes(report.estimated_working_bytes)}. The run can still fail if the disk fills.`,
    confirmLabel: "Accept risk",
    placeholder: "Why this storage margin is acceptable for this run",
    requiredPhrase
  });
  if (!decision) return false;
  state.acknowledgements = state.acknowledgements.filter((item) => item && item.code !== "low_disk_space");
  state.acknowledgements.push({
    code: "low_disk_space",
    confirmed: true,
    decision: "accepted-risk",
    reason: decision.reason,
    acknowledgement: decision.phrase,
    storage_signature: storageSignature(report),
    free_bytes: Number(report.free_bytes || 0),
    estimated_working_bytes: Number(report.estimated_working_bytes || 0),
    output_root: report.output_root,
    engine: (report.estimate_basis || {}).engine || selectedEngine(),
    recorded_at: new Date().toISOString()
  });
  renderStoragePreflight();
  renderBuildAvailability();
  toast("Storage risk recorded", "The acknowledgement will remain attached to this run.", "warning", 6500);
  return true;
}

async function acknowledgeLowDiskAndBuild() {
  if (await acknowledgeLowDisk()) startBuild();
}

async function acknowledgeKnownRecoveryRepeat(payload) {
  const evidence = payload && payload.evidence && typeof payload.evidence === "object" ? payload.evidence : {};
  const signature = String(evidence.attempt_signature || "");
  if (!signature) return false;
  const decision = await confirmWithExactPhrase({
    kicker: "Repeated recovery",
    title: "Repeat an unchanged failed attempt?",
    detail: `${String(payload.error || "This exact recovery already failed.")} ${String(evidence.recommended_action || "Change a justified input or inspect the preserved evidence first.")}`,
    confirmLabel: "Repeat unchanged attempt",
    placeholder: "Why repeating unchanged inputs is justified",
    requiredPhrase: String(payload.required_phrase || "REPEAT RECOVERY")
  });
  if (!decision) return false;
  state.acknowledgements = state.acknowledgements.filter((item) => item && item.code !== "known_recovery_repeat");
  state.acknowledgements.push({
    code: "known_recovery_repeat",
    confirmed: true,
    decision: "accepted-risk",
    reason: decision.reason,
    acknowledgement: decision.phrase,
    attempt_signature: signature,
    previous_attempt_id: evidence.previous_attempt_id || null,
    recorded_at: new Date().toISOString()
  });
  return true;
}

async function approveDependency(name) {
  const item = ((state.dependencies || {}).checks || []).find((dependency) => dependency.name === name);
  if (!item) return;
  const approved = await confirmAction({
    kicker: "Local dependency",
    title: `Install ${item.label}`,
    detail: (item.install && item.install.action) || item.detail,
    confirmLabel: "Approve install"
  });
  if (!approved) return;
  try {
    setBusy("dependency", true);
    renderDependencies();
    setBadge($("preflightStatus"), "Installing", "running");
    toast(`Installing ${item.label}`, "The local tool environment is being updated.", "info", 0);
    const result = await api("/api/dependencies/install", { name });
    const job = (result.job || result.install_job || result.install_status || result.job_id) ? dependencyJobFromResponse(result) : null;
    if (job && dependencyJobIsRunning(job)) {
      state.dependencyJob = { ...job, name: job.name || name, startedAtClient: Date.parse(job.started_at || "") || Date.now() };
      renderDependencies();
      scheduleDependencyPoll(900);
      toast(`Preparing ${item.label}`, "Installation continues locally and survives page refresh.", "info", 5000);
      return;
    }
    state.dependencies = result.status_after || result.dependencies || await api("/api/dependencies/status");
    renderDependencies();
    renderBuildAvailability();
    const installDetail = result.ok ? `${item.label} passed its local readiness check.` : result.error || String(result.output || "Install needs attention").split("\n").pop();
    toast(result.ok ? "Dependency ready" : "Install needs attention", installDetail, result.ok ? "success" : "warning", 7000);
  } catch (error) {
    toast("Install failed", error.message, "error", 0);
  } finally {
    setBusy("dependency", false);
    renderPlan();
  }
}

function renderDependencyActivity() {
  const panel = $("dependencyActivity");
  const job = state.dependencyJob;
  panel.hidden = !job;
  if (!job) return;
  $("dependencyActivityTitle").textContent = job.label || `Preparing ${humanize(job.name || "build engine")}`;
  const elapsed = Number((job.progress || {}).elapsed_seconds);
  const clientElapsed = job.startedAtClient ? (Date.now() - job.startedAtClient) / 1000 : 0;
  $("dependencyActivityElapsed").textContent = `Elapsed ${formatDuration(Number.isFinite(elapsed) ? elapsed : clientElapsed)}`;
  $("dependencyActivityMessage").textContent = job.message || humanize((job.progress || {}).stage) || "Installing into dronestrata's local tool environment.";
  const cancellationPending = dependencyCancellationPending(job);
  const cancelButton = $("cancelDependencyInstall");
  cancelButton.disabled = cancellationPending || state.busy.has("dependencyCancel");
  cancelButton.querySelector("span").textContent = cancellationPending || state.busy.has("dependencyCancel") ? "Cancelling" : "Cancel install";
  const rawPercent = (job.progress || {}).percent;
  const percent = rawPercent === null || rawPercent === undefined ? Number.NaN : Number(rawPercent);
  const fill = $("dependencyProgress");
  const track = $("dependencyProgressTrack");
  if (Number.isFinite(percent)) {
    fill.className = "progressFill";
    fill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
    track.setAttribute("aria-valuenow", String(Math.round(percent)));
    track.removeAttribute("aria-valuetext");
  } else {
    fill.className = "progressFill indeterminate";
    fill.style.width = "35%";
    track.removeAttribute("aria-valuenow");
    track.setAttribute("aria-valuetext", (job.progress || {}).stage || job.status || "Installing");
  }
}

async function cancelDependencyInstall() {
  const job = state.dependencyJob;
  if (!job || !job.job_id || state.busy.has("dependencyCancel")) return;
  try {
    setBusy("dependencyCancel", true);
    state.dependencyJob = { ...job, cancel_requested: true, message: "Stopping the supervised install and cleaning its staging area." };
    renderDependencies();
    const response = await api("/api/dependencies/cancel", { job_id: job.job_id });
    const next = dependencyJobFromResponse(response, job);
    if (dependencyJobIsRunning(next)) {
      state.dependencyJob = { ...job, ...next, cancel_requested: true };
      scheduleDependencyPoll(300);
    } else {
      state.dependencyJob = null;
      state.dependencies = response.dependencies || response.status_after || await api("/api/dependencies/status");
      toast("Install cancelled", next.message || "The managed install was stopped and cleaned up.", "warning", 6500);
    }
  } catch (error) {
    state.dependencyJob = job;
    toast("Could not cancel install", error.message, "error", 0);
  } finally {
    setBusy("dependencyCancel", false);
    renderDependencies();
    renderPlan();
  }
}

function scheduleDependencyPoll(delay = 2000) {
  window.clearTimeout(state.dependencyPollTimer);
  state.dependencyPollTimer = window.setTimeout(refreshDependencyJob, delay);
}

async function refreshDependencyJob() {
  const job = state.dependencyJob;
  if (!job || !job.job_id) return;
  try {
    const response = await api(`/api/dependencies/install-status?id=${encodeURIComponent(job.job_id)}`);
    const next = dependencyJobFromResponse(response, job);
    if (dependencyJobIsRunning(next)) {
      state.dependencyJob = { ...job, ...next };
      renderDependencies();
      scheduleDependencyPoll();
      return;
    }
    state.dependencyJob = null;
    state.dependencies = response.dependencies || response.status_after || await api("/api/dependencies/status");
    renderDependencies();
    renderBuildAvailability();
    const cancelled = ["cancelled", "canceled"].includes(String(next.status || "").toLowerCase());
    toast(cancelled ? "Install cancelled" : next.ok === false || next.status === "failed" ? "Install needs attention" : "Build engine ready", next.error || next.message || (cancelled ? "The managed install was stopped and cleaned up." : "The readiness probe completed."), cancelled || next.ok === false || next.status === "failed" ? "warning" : "success", 7000);
  } catch (error) {
    state.dependencyJob = null;
    renderDependencies();
    toast("Install status unavailable", `${error.message} Refresh to recover the persisted install status.`, "warning", 0);
  }
}

function renderPlan() {
  if (!state.inspection) return;
  const suggestion = state.suggestion || {};
  const plan = state.plan || {};
  const hardware = (((state.projectStatus || {}).environment || {}).hardware) || {};
  const engine = selectedEngine();
  const engineNames = { colmap: "COLMAP CUDA", micmac: "MicMac CPU", odm: "OpenDroneMap" };
  const effective = { ...suggestion, ...state.overrides };
  const georef = effective.georef_mode || "none";
  const autoExcluded = effective.photo_selection_policy === "keep_all" ? 0 : Array.isArray(effective.excluded_images) ? effective.excluded_images.length : 0;
  const selectedPhotos = Math.max(0, Number(state.inspection.image_count || 0) - autoExcluded);
  const decisions = [
    ["Engine", engineNames[engine] || humanize(engine), engine === "colmap" ? "GPU reconstruction" : engine === "micmac" ? "Hardened local CPU" : "Local fallback"],
    ["Reference", georef === "exif" ? "Photo GPS to UTM" : georef === "gcp" ? "Ground control to UTM" : "Unreferenced", effective.require_utm === false ? "UTM check disabled" : "UTM required"],
    ["Surface", humanize(effective.dense_quality || "balanced"), effective.generate_3d_surface === false ? "Orientation diagnostic only" : "DSM plus true ortho"],
    ["Matching", humanize(effective.tiepoint_profile || "standard"), humanize(effective.neighbor_strategy || "sequential")],
    ["Photo set", `${selectedPhotos} selected`, autoExcluded ? `${autoExcluded} safe exclusion${autoExcluded === 1 ? "" : "s"}` : "Every readable frame retained"],
    ["Validation", "Automatic QA", "Coverage, sharpness, seams, alignment"]
  ];
  $("planDecisions").innerHTML = decisions.map(([label, value, detail]) => `<div class="decision"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong><small>${escapeHtml(detail)}</small></div>`).join("");
  const overrideKeys = Object.keys(state.overrides);
  const summary = $("overrideSummary");
  summary.hidden = overrideKeys.length === 0;
  summary.textContent = overrideKeys.length ? `${overrideKeys.length} explicit override${overrideKeys.length === 1 ? "" : "s"}: ${overrideKeys.map(humanize).join(", ")}` : "";
  const estimate = plan.estimated_seconds || (plan.plan && plan.plan.estimated_seconds);
  const storageNeedsDecision = Boolean(storageReport() && storageReport().ok === false && !hasAcknowledgement("low_disk_space"));
  $("buildEstimate").textContent = separateSurveyDecisionRequired()
    ? "Survey decision required"
    : georeferencePreflightReason()
      ? "Reference input required"
    : dependencyBlockers().length
      ? "Engine setup required"
      : storageNeedsDecision
        ? "Storage decision required"
        : estimate ? `Estimated ${formatDuration(estimate)}` : `${selectedPhotos} photos ready`;
  $("buildContract").textContent = `UTM orthomosaic, DSM, confidence evidence, and automatic QA · ${selectedPhotos} selected photo${selectedPhotos === 1 ? "" : "s"}`;
  $("planReason").textContent = hardware.engine_gpu && hardware.engine_gpu.reason ? hardware.engine_gpu.reason : "Hardware, metadata, terrain, and texture checks set the processing path.";
  renderBuildAvailability();
}

function activePreflightBusyKey() {
  const blockingKeys = ["start", "retry", "upload", "inspect", "dependencyCancel", "dependency", "project"];
  return blockingKeys.find((key) => state.busy.has(key)) || (state.dependencyJob ? "dependencyJob" : "");
}

function preflightBusyPresentation(key) {
  const retryCopy = state.restartMode === "resume_post_dense"
    ? ["Verifying saved surface", "Checking every surface hash before continuing with DSM and orthomosaic generation.", "Starting resume"]
    : ["Preparing a full rebuild", "Preserving the prior evidence while a new run starts from the source photos.", "Starting rebuild"];
  const defaults = {
    start: ["Verifying photo identity", "Hashing every selected source photo before the run is created.", "Starting build"],
    retry: retryCopy,
    upload: ["Preparing uploaded photos", "Receiving and indexing the selected photo set locally.", "Preparing photos"],
    inspect: ["Inspecting photos", "Reading metadata and preparing the automatic hardware-aware plan.", "Preparing plan"],
    dependencyCancel: ["Stopping engine setup", "Waiting for the managed local install to stop cleanly.", "Stopping setup"],
    dependency: ["Checking the map engine", "Verifying the approved local engine installation.", "Checking engine"],
    dependencyJob: ["Preparing the map engine", "The approved local installation continues in the background.", "Preparing engine"],
    project: ["Loading project", "Restoring the selected project and its saved run evidence.", "Loading project"]
  };
  const [fallbackTitle, fallbackDetail, buildLabel] = defaults[key] || ["Working locally", "The current operation is still active.", "Please wait"];
  const canUsePhotoFeedback = ["start", "upload", "inspect"].includes(key) && state.operationFeedback;
  const feedback = canUsePhotoFeedback ? state.operationFeedback : null;
  const startedAt = key === "dependencyJob"
    ? Number((state.dependencyJob || {}).startedAtClient || Date.parse((state.dependencyJob || {}).started_at || "") || Date.now())
    : Number(state.busyStartedAt.get(key) || Date.now());
  return {
    key,
    title: (feedback && feedback.title) || fallbackTitle,
    detail: (feedback && feedback.detail) || fallbackDetail,
    buildLabel,
    startedAt
  };
}

function formatBusyElapsed(startedAt) {
  const seconds = Math.max(0, Math.floor((Date.now() - Number(startedAt || Date.now())) / 1000));
  if (seconds < 60) return `${seconds}s elapsed`;
  return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s elapsed`;
}

function syncBusyUiTimer(active) {
  if (active && !state.busyUiTimer) {
    state.busyUiTimer = window.setInterval(() => renderBuildAvailability(), 1000);
  } else if (!active && state.busyUiTimer) {
    window.clearInterval(state.busyUiTimer);
    state.busyUiTimer = null;
  }
}

function renderBuildAvailability() {
  const blockers = dependencyBlockers();
  const enoughPhotos = Number((state.inspection || {}).image_count || 0) >= 3;
  const extensions = (state.inspection || {}).extensions || {};
  const rawBlocked = Number((state.inspection || {}).raw_photo_count || extensions[".dng"] || extensions.dng || 0) > 0 || ((state.inspection || {}).preflight_blockers || []).some((item) => item.code === "raw_conversion_required");
  const storage = storageReport();
  const storageBlocked = Boolean(storage && storage.ok === false && !hasAcknowledgement("low_disk_space"));
  const running = isBuildRunning();
  const structuralBlockers = inspectionBlockers();
  const structuralBlocked = structuralBlockers.length > 0;
  const separateSurveyBlocked = separateSurveyDecisionRequired();
  const referenceBlockedReason = georeferencePreflightReason();
  const busyKey = activePreflightBusyKey();
  const activity = busyKey ? preflightBusyPresentation(busyKey) : null;
  const busy = Boolean(activity);
  const ready = enoughPhotos && !rawBlocked && !structuralBlocked && !separateSurveyBlocked && !referenceBlockedReason && !storageBlocked && blockers.length === 0 && !running && !busy;
  const buildButton = $("buildMapButton");
  const expertButton = $("expertButton");
  buildButton.disabled = !ready;
  expertButton.disabled = running || busy;
  buildButton.classList.toggle("is-busy", busy && !running);
  expertButton.classList.toggle("is-busy", busy && !running);
  buildButton.querySelector(".buttonLabel").textContent = running ? "Build running" : activity ? activity.buildLabel : "Build Map";
  expertButton.querySelector(".buttonLabel").textContent = running ? "Locked during build" : activity ? "Settings loading" : "Expert controls";

  const blockedReason = !enoughPhotos
    ? "Select at least three usable photos before building."
    : rawBlocked
      ? "Convert DNG inputs to a supported full-resolution format before building."
        : structuralBlocked
        ? (structuralBlockers[0].message || "Resolve the photo-set blocker before building.")
        : separateSurveyBlocked
          ? "Choose a detected survey or review the full-set override before building."
          : referenceBlockedReason
            ? referenceBlockedReason
          : storageBlocked
            ? "Review the measured storage margin before building."
            : blockers.length
              ? (blockers[0].detail || "Prepare the selected local map engine before building.")
              : "";
  const actionDetailId = "preflightActionDetail";
  if (running || activity) {
    buildButton.setAttribute("aria-describedby", actionDetailId);
    expertButton.setAttribute("aria-describedby", actionDetailId);
  } else {
    buildButton.setAttribute("aria-describedby", blockedReason ? "buildEstimate" : "buildContract");
    expertButton.removeAttribute("aria-describedby");
  }
  buildButton.title = running ? "This map build is already running" : activity ? activity.detail : blockedReason;
  expertButton.title = running ? "Settings are locked to the active run and unlock when it finishes" : activity ? "Settings unlock automatically when this operation finishes" : "Review optional processing overrides";

  const actionState = $("preflightActionState");
  actionState.hidden = !running && !activity;
  $("preflightBand").setAttribute("aria-busy", busy ? "true" : "false");
  if (running) {
    $("preflightActionTitle").textContent = "Map build in progress";
    $("preflightActionDetail").textContent = "Settings are locked to this run. Live stage, progress, and engine activity are shown below.";
    $("preflightActionElapsed").textContent = "Active";
  } else if (activity) {
    $("preflightActionTitle").textContent = activity.title;
    $("preflightActionDetail").textContent = `${activity.detail} Controls unlock automatically when this finishes.`;
    $("preflightActionElapsed").textContent = formatBusyElapsed(activity.startedAt);
  }
  syncBusyUiTimer(busy);
  if (running) {
    setBadge($("preflightStatus"), "Build active", "running");
  } else if (busy) {
    setBadge($("preflightStatus"), "Working", "running");
  } else if (blockers.length || rawBlocked || structuralBlocked || separateSurveyBlocked || referenceBlockedReason || storageBlocked) {
    setBadge($("preflightStatus"), "Blocked", "bad");
  } else if (!enoughPhotos) {
    setBadge($("preflightStatus"), "Needs photos", "neutral");
  } else {
    setBadge($("preflightStatus"), "Ready", "ok");
  }
}

function updateWorkflow(active) {
  const order = ["photos", "preflight", "build", "review"];
  const activeIndex = order.indexOf(active);
  $$('[data-workflow-step]').forEach((element) => {
    const index = order.indexOf(element.dataset.workflowStep);
    element.classList.toggle("active", index === activeIndex);
    element.classList.toggle("done", index < activeIndex);
    if (index === activeIndex) element.setAttribute("aria-current", "step");
    else element.removeAttribute("aria-current");
  });
}

async function refreshPlanEvidence(options = {}) {
  if (!state.inspection || inspectionBlockers().length) return null;
  const photosDir = $("photosDir").value.trim() || state.inspection.path;
  const planResponse = await api("/api/map/command-plan", { photos_dir: photosDir, config: { ...state.overrides } });
  state.plan = planResponse.plan || planResponse;
  state.inspection = planResponse.inspection || state.inspection;
  if (planResponse.preflight) state.preflight = planResponse.preflight;
  if (!state.preflight && options.bootstrap) {
    const inspectionResponse = await api("/api/photos/inspect", { photos_dir: photosDir, strong_fingerprint: false });
    state.preflight = inspectionResponse.preflight || null;
  }
  return planResponse;
}

async function inspectPhotos(options = {}) {
  if (isBuildRunning()) {
    toast("Build is using this project", "Stop the current build before choosing or inspecting another photo set.", "warning", 7000);
    $("stopBuildButton").focus();
    return;
  }
  const photosDir = $("photosDir").value.trim();
  if (!photosDir) {
    toast("Choose a photo folder", "Browse the server or upload flight photos first.", "warning");
    $("photosDir").focus();
    return;
  }
  try {
    setBusy("inspect", true);
    showActivity("Inspecting flight photos", null, "Reading image count, GPS, capture time, flight breaks, texture, and resolution.");
    const response = await api("/api/projects/current", {
      action: "select_dataset",
      photos_dir: photosDir,
      strong_fingerprint: false
    });
    state.inspection = response.inspection;
    state.suggestion = response.suggestion;
    state.preflight = response.preflight || null;
    state.selectedRunId = null;
    state.capture = null;
    state.captureOverrideDirty = false;
    hydrateProject(response.project);
    renderProject();
    renderDataset();
    renderStoragePreflight();
    renderDependencies();
    renderPlan();
    if (inspectionBlockers().length) {
      const blocker = inspectionBlockers().find((item) => item.code === "raw_conversion_required") || inspectionBlockers()[0];
      const rawBlocked = blocker.code === "raw_conversion_required";
      showActivity(rawBlocked ? "Input conversion required" : "Photo set blocked", 100, blocker.message || "This photo set cannot enter reconstruction yet.", "error");
      toast(rawBlocked ? "Photos need conversion" : "Photos cannot build yet", blocker.message || "Resolve the input blocker, then inspect the folder again.", "warning", 8000);
      $("datasetNotice").scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }
    showActivity("Preparing automatic plan", 86, "Matching the photo evidence to the available hardware and output contract.");
    const planResponse = await refreshPlanEvidence();
    state.suggestion = response.suggestion || (planResponse && planResponse.config) || state.suggestion;
    renderDataset();
    renderStoragePreflight();
    renderDependencies();
    renderPlan();
    if (separateSurveyDecisionRequired()) {
      showActivity("Survey decision required", 100, "Choose a managed survey subset or explicitly approve the full photo set.", "warning");
      toast("Separate surveys detected", "Choose one survey or review the full-set override before building.", "warning", 7500);
    } else if (dependencyBlockers().length) {
      showActivity("Engine setup required", 100, "The selected local build engine must pass its readiness check before reconstruction.", "warning");
      toast("Build engine needs attention", "Review the local engine action in the automatic plan.", "warning", 7500);
    } else if (storageReport() && storageReport().ok === false && !hasAcknowledgement("low_disk_space")) {
      showActivity("Storage decision required", 100, "Review the measured free space and working-space estimate before building.", "warning");
      toast("Storage margin needs review", "The exact free-space evidence is shown in the automatic plan.", "warning", 7500);
    } else {
      showActivity("Preflight ready", 100, `${state.inspection.image_count} photos inspected. Automatic settings are ready.`);
      toast("Photo set ready", "Automatic preflight completed.", "success");
    }
    $("preflightBand").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showActivity("Photo inspection blocked", 100, error.message, "error");
    toast("Could not inspect photos", error.message, "error", 0);
  } finally {
    setBusy("inspect", false);
    if (!options.keepActivity) hideActivity(1300);
  }
}

async function uploadPhotos(files) {
  if (isBuildRunning()) {
    toast("Build is using this project", "Stop the current build before uploading another photo set.", "warning", 7000);
    return;
  }
  const selected = Array.from(files || []);
  if (!selected.length) return;
  const form = new FormData();
  form.append("role", "photos");
  selected.forEach((file) => form.append("file", file, file.webkitRelativePath || file.name));
  const started = performance.now();
  try {
    setBusy("upload", true);
    $("cancelPhotoActivity").hidden = false;
    showActivity(`Uploading ${files.length} file(s)`, 0, "Starting local transfer.");
    const result = await apiFormWithProgress("/api/files/upload", form, (loaded, total) => {
      const percent = total ? loaded / total * 100 : 0;
      const elapsed = Math.max(.2, (performance.now() - started) / 1000);
      const rate = loaded / elapsed;
      const remaining = rate > 0 ? (total - loaded) / rate : null;
      showActivity(`Uploading ${files.length} file(s)`, percent, `${formatBytes(loaded)} of ${formatBytes(total)}${remaining && percent < 100 ? `, ${formatDuration(remaining)} remaining` : ""}`);
    });
    $("cancelPhotoActivity").hidden = true;
    $("photosDir").value = result.usable_path || result.path;
    showActivity("Upload received", 100, "Indexing the uploaded photo set.");
    await inspectPhotos({ keepActivity: true });
    if (result.warning) toast("Upload completed with a note", result.warning, "warning", 7000);
  } catch (error) {
    const cancelled = error.message === "Upload cancelled";
    showActivity(cancelled ? "Upload cancelled" : "Upload failed", 100, cancelled ? "No new photo set was selected." : error.message, cancelled ? "warning" : "error");
    toast(cancelled ? "Upload cancelled" : "Upload failed", cancelled ? "The local transfer was stopped." : error.message, cancelled ? "warning" : "error", cancelled ? 5000 : 0);
  } finally {
    $("cancelPhotoActivity").hidden = true;
    state.uploadRequest = null;
    setBusy("upload", false);
    $("photoFolderUpload").value = "";
    $("photoFilesUpload").value = "";
    hideActivity(1500);
  }
}

function renderPendingBuildStart() {
  const message = "Verifying the selected photos before the reconstruction process is created.";
  state.mapActivityJobId = "";
  state.mapActivitySignature = "";
  state.lastEngineActivityAt = Date.now();
  $("buildBand").hidden = false;
  $("resultsBand").hidden = true;
  $("stopBuildButton").hidden = true;
  $("buildMessage").textContent = message;
  setBadge($("buildStateBadge"), "Verifying photos", "running");
  renderProgress({
    running: true,
    stage: "prepare_dataset",
    message,
    progress: {
      schema: "dronestrata.build-progress/v2",
      percent: 0,
      overall_determinate: false,
      current_stage: "prepare_dataset",
      current_label: "Verifying source photos",
      stage_determinate: false,
      estimate_label: "Time remaining unavailable",
      eta_basis: "unavailable",
      confidence: "unavailable",
      detail: "Hashing source files so this run remains reproducible.",
      counters: {}
    }
  });
  renderEvents([{ level: "info", stage: "prepare_dataset", message: "Verifying source photo identity", timestamp: new Date().toISOString() }]);
  updateWorkflow("build");
}

async function recoverActiveBuildAfterStartError(error) {
  const ambiguousFailure = !(error instanceof ApiError) || error.status === 409 || error.status >= 500;
  if (!ambiguousFailure) return false;
  try {
    const status = await api("/api/map/status");
    if (!status || !status.running) return false;
    recordMapTransport(true);
    state.selectedRunId = status.job_id || null;
    adoptMapSnapshot(status);
    renderMapStatus(state.map || state.liveMap || status);
    await refreshDurableState().catch(() => {});
    scheduleMapPoll(900);
    toast("Map build confirmed active", "The start response was interrupted, so dronestrata recovered the live run status.", "success", 7000);
    return true;
  } catch (_) {
    return false;
  }
}


const MAP_DETAIL_SCALES = { maximum: 1.0, high: 1.5, balanced: 3.0 };

function renderMapDetailChooser() {
  const chooser = $("mapDetailChooser");
  const gsd = (state.inspection && state.inspection.gsd_assessment) || {};
  const native = Number(gsd.estimated_cm_per_pixel);
  if (!Number.isFinite(native) || native <= 0) {
    chooser.hidden = true;
    state.mapDetailResolution = null;
    return;
  }
  const notes = {
    maximum: ["detailMaximumNote", "Native camera detail"],
    high: ["detailHighNote", "coarser, faster"],
    balanced: ["detailBalancedNote", "coarser, fastest"],
  };
  Object.entries(MAP_DETAIL_SCALES).forEach(([key, scale]) => {
    const cm = Math.round(native * scale * 10) / 10;
    const [noteId, suffix] = notes[key];
    $(noteId).textContent = key === "maximum"
      ? `${cm} cm/px — everything the camera captured`
      : `${cm} cm/px — ${suffix}`;
  });
  chooser.hidden = false;
  applyMapDetailChoice();
}

function applyMapDetailChoice() {
  const gsd = (state.inspection && state.inspection.gsd_assessment) || {};
  const native = Number(gsd.estimated_cm_per_pixel);
  const selected = document.querySelector('input[name="mapDetail"]:checked');
  if (!Number.isFinite(native) || native <= 0 || !selected) {
    state.mapDetailResolution = null;
    return;
  }
  const scale = MAP_DETAIL_SCALES[selected.value] || 1.0;
  state.mapDetailResolution = Math.min(0.25, Math.max(0.02, Math.round(native * scale * 10) / 1000));
}

async function startBuild() {
  if (!state.inspection) return inspectPhotos();
  let started = false;
  try {
    setBusy("start", true);
    showActivity("Verifying photo identity", null, "Hashing the selected photos before a new run is created.");
    renderPendingBuildStart();
    $("buildBand").scrollIntoView({ behavior: "smooth", block: "start" });
    const detailConfig = { ...state.overrides };
    if (state.mapDetailResolution && detailConfig.ortho_resolution_m === undefined) {
      // The operator's pre-render detail choice; an explicit expert override wins.
      detailConfig.ortho_resolution_m = state.mapDetailResolution;
    }
    const payload = {
      photos_dir: $("photosDir").value.trim(),
      config: detailConfig,
      acknowledgements: currentAcknowledgements(),
      strong_fingerprint: true
    };
    const response = await api("/api/map/start", payload);
    recordMapTransport(true);
    const startedStatus = response.status || response;
    state.selectedRunId = startedStatus.job_id || null;
    adoptMapSnapshot(startedStatus);
    renderMapStatus(state.map || state.liveMap || startedStatus);
    await refreshDurableState();
    scheduleMapPoll(900);
    started = true;
    toast("Map build started", `${state.map.image_count || state.inspection.image_count} photos queued.`, "success");
  } catch (error) {
    started = await recoverActiveBuildAfterStartError(error);
    if (started) {
      // The live status is now authoritative even though the original response was lost.
    } else if (handleSeparateSurveyBuildError(error)) {
      // The full-set choice remains available next to the detected survey subsets.
    } else if (error instanceof ApiError && error.status === 507 && error.payload && error.payload.error_code === "low_disk_space") {
      state.preflight = error.payload.preflight || state.preflight;
      renderStoragePreflight();
      const accepted = await acknowledgeLowDisk();
      if (accepted) window.setTimeout(startBuild, 0);
    } else {
      toast("Build could not start", error.message, "error", 0);
    }
    if (!started) renderMapStatus(state.map || {});
  } finally {
    setBusy("start", false);
    renderBuildAvailability();
    hideActivity(500);
  }
}

async function stopBuild() {
  const activeStatus = state.liveMap || state.map || {};
  const surfaceSaved = resumeAvailableFor(activeStatus, durableActiveRun() || {});
  const approved = await confirmAction({
    kicker: "Active build",
    title: "Stop map build?",
    detail: surfaceSaved
      ? "The process stops cleanly. Its verified dense surface stays available to resume, and a full rebuild remains your choice."
      : "The process stops cleanly. Its logs and evidence stay preserved; rebuilding starts from the source photos.",
    confirmLabel: "Stop build",
    danger: true
  });
  if (!approved) return;
  try {
    const response = await api("/api/map/stop", {});
    const stoppedStatus = response.status || { ...(state.liveMap || state.map), stop_requested: true, message: response.message };
    adoptMapSnapshot(stoppedStatus);
    renderMapStatus(state.map || state.liveMap || stoppedStatus);
    toast("Stop requested", "The active engine is terminating cleanly.", "warning");
  } catch (error) {
    toast("Stop request failed", error.message, "error", 0);
  }
}

function dsmFillRetryAction(failure) {
  const actions = failure && Array.isArray(failure.actions) ? failure.actions : [];
  const action = actions.find((item) => item && item.code === "retry_with_dsm_fill_distance");
  if (!action || String(action.resume_mode || "") !== "resume_post_dense") return null;
  const fillDistance = Number(action.dsm_fill_distance_m);
  if (!Number.isFinite(fillDistance) || fillDistance < 0.1 || fillDistance > 50) return null;
  return { ...action, resume_mode: "resume_post_dense", dsm_fill_distance_m: fillDistance };
}

function dsmFillLabel(fillDistance) {
  return Number(fillDistance).toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
}

async function retryWithDsmFillDistance(runId, action) {
  const normalized = dsmFillRetryAction({ actions: [action] });
  if (!normalized) {
    toast("Recovery setting unavailable", "The saved recovery action is incomplete. Resume with current settings, adjust settings, or rebuild from photos.", "warning", 7000);
    return;
  }
  const fillDistance = normalized.dsm_fill_distance_m;
  const fillLabel = dsmFillLabel(fillDistance);
  const approved = await confirmAction({
    kicker: "Saved-surface recovery",
    title: `Resume with ${fillLabel} m DSM fill?`,
    detail: `Photo matching, camera alignment, global georeferencing, and dense stereo reconstruction stay retained. DroneStrata will verify and restore that checkpoint, then rerun dense-cloud crop/outlier filtering, DSM rasterization with gaps filled up to ${fillLabel} m, orthomosaic generation, and product QA. Wider interpolation may reduce local surface fidelity inside unsupported gaps. Final QA and any locked quality-baseline gates remain unchanged, so the candidate can still be rejected. The ${fillLabel} m value applies only to this attempt; saved automatic and expert defaults stay unchanged.`,
    confirmLabel: `Resume with ${fillLabel} m fill`
  });
  if (!approved) return;
  await retryRun(runId, "resume_post_dense", { dsm_fill_distance_m: fillDistance });
}

async function retryRun(runId, mode = "retry_new_run", attemptOverrides = {}) {
  const resumesSurface = mode === "resume_post_dense";
  const attemptOnlyOverrides = attemptOverrides && typeof attemptOverrides === "object" && !Array.isArray(attemptOverrides)
    ? { ...attemptOverrides }
    : {};
  if (isBuildRunning()) {
    toast("A build is already active", `Stop the current build before ${resumesSurface ? "resuming" : "rebuilding"}.`, "warning", 7000);
    return;
  }
  const selected = state.runs.find((run) => run.run_id === runId)
    || ((state.map || {}).job_id === runId ? state.map : null);
  if (selected && !retryAllowedFor(selected, selected, selected.product || {})) {
    toast("Build restart is not available", "This run is marked non-retryable. Review its preserved evidence or start a new build from the photo set.", "warning", 7000);
    return;
  }
  if (resumesSurface && selected && !resumeAvailableFor(selected, selected)) {
    toast("Saved surface is unavailable", "This run has no verified post-dense checkpoint. Rebuild from the source photos instead.", "warning", 7000);
    return;
  }
  try {
    state.restartMode = mode;
    setBusy("retry", true);
    const response = await api("/api/map/resume", {
      run_id: runId,
      mode,
      overrides: { ...state.overrides, ...attemptOnlyOverrides },
      acknowledgements: currentAcknowledgements()
    });
    recordMapTransport(true);
    const restartedStatus = response.status || response;
    state.selectedRunId = restartedStatus.job_id || null;
    adoptMapSnapshot(restartedStatus);
    renderMapStatus(state.map || state.liveMap || restartedStatus);
    await refreshDurableState();
    switchView("map");
    scheduleMapPoll(900);
    toast(
      resumesSurface ? "Resume started" : "Full rebuild started",
      resumesSurface
        ? Number.isFinite(Number(attemptOnlyOverrides.dsm_fill_distance_m))
          ? `DroneStrata is verifying the saved surface, then rerunning filtering, DSM rasterization with up to ${dsmFillLabel(attemptOnlyOverrides.dsm_fill_distance_m)} m fill, orthomosaic generation, and QA. The fill distance applies only to this attempt; final QA and baseline gates are unchanged.`
          : "DroneStrata is verifying the source photos and every saved-surface hash, then rerunning DSM, orthomosaic, and QA. Camera alignment and dense reconstruction are reused."
        : "DroneStrata is rerunning alignment, georeferencing, dense reconstruction, DSM, orthomosaic, and QA from the source photos. This is the longest recovery path; the prior run remains preserved.",
      "success"
    );
  } catch (error) {
    if (handleSeparateSurveyBuildError(error)) {
      // Retry remains pending until the operator chooses a subset or the full set.
    } else if (error instanceof ApiError && error.status === 422 && error.payload && error.payload.error_code === "known_recovery_repeat") {
      const accepted = await acknowledgeKnownRecoveryRepeat(error.payload);
      if (accepted) window.setTimeout(() => retryRun(runId, mode, attemptOnlyOverrides), 0);
    } else if (error instanceof ApiError && error.status === 507 && error.payload && error.payload.error_code === "low_disk_space") {
      state.preflight = error.payload.preflight || state.preflight;
      renderStoragePreflight();
      const accepted = await acknowledgeLowDisk();
      if (accepted) window.setTimeout(() => retryRun(runId, mode, attemptOnlyOverrides), 0);
    } else {
      toast(resumesSurface ? "Resume blocked" : "Rebuild failed", error.message, "error", 0);
    }
  } finally {
    setBusy("retry", false);
    state.restartMode = null;
  }
}

function handleSeparateSurveyBuildError(error) {
  if (!(error instanceof ApiError) || error.status !== 422 || !error.payload || error.payload.error_code !== "separate_surveys_review") return false;
  if (error.payload.inspection) state.inspection = error.payload.inspection;
  else if (error.payload.segment_assessment && state.inspection) state.inspection = { ...state.inspection, segment_assessment: error.payload.segment_assessment };
  state.acknowledgements = state.acknowledgements.filter((item) => item && item.code !== "combine_separate_surveys");
  renderDataset();
  renderBuildAvailability();
  toast("Separate surveys need a decision", error.message, "warning", 8000);
  $("surveyChoices").scrollIntoView({ behavior: "smooth", block: "center" });
  return true;
}

function canonicalProgressStage(stage) {
  return {
    calibrate_camera: "solve_cameras",
    refine_alignment: "solve_cameras",
    merge_alignment: "solve_cameras",
    dense: "build_surface",
    orthomosaic: "build_orthomosaic",
    qa: "inspect_outputs"
  }[stage] || stage;
}

function progressStageIndex(stage) {
  return stageDefinitions.findIndex(([key]) => key === canonicalProgressStage(stage));
}

function legacyDenseTotal(status, progress, depthMaps, sourceImages) {
  const messages = (status.events || []).map((event) => String(event.message || ""));
  let registeredImages = 0;
  for (const message of messages) {
    const match = message.match(/Processing view\s+\d+\s*\/\s*(\d+)/i);
    if (match) registeredImages = Math.max(registeredImages, Number(match[1]) || 0);
  }
  if (!registeredImages) registeredImages = sourceImages;
  let mapsPerImage = messages.some((message) => /geom_consistency:\s*1\b/i.test(message)) ? 2
    : messages.some((message) => /geom_consistency:\s*0\b/i.test(message)) ? 1
      : 0;
  if (!mapsPerImage) {
    const legacyStagePercent = Number(progress.stage_percent);
    const impliedTotal = legacyStagePercent > 0 ? depthMaps / (legacyStagePercent / 100) : 0;
    const impliedMultiplier = registeredImages > 0 ? Math.round(impliedTotal / registeredImages) : 0;
    mapsPerImage = [1, 2].includes(impliedMultiplier) ? impliedMultiplier : 2;
  }
  return Math.max(1, registeredImages * mapsPerImage);
}

function stageEvidence(progress, status) {
  const counters = progress.counters || {};
  const trustedModel = progress.schema === "dronestrata.build-progress/v2" || Number(progress.model_version) >= 2;
  let completed = Number(progress.completed_units ?? progress.stage_completed_units);
  let total = Number(progress.total_units ?? progress.stage_total_units);
  let unit = String(progress.unit || progress.stage_unit || "items");
  let hasCounts = Number.isFinite(completed) && Number.isFinite(total) && total > 0;
  let stagePercent = Number(progress.stage_percent);
  let determinate = progress.stage_determinate === true && (trustedModel ? Number.isFinite(stagePercent) : hasCounts);
  const stage = canonicalProgressStage(progress.current_stage || status.stage || "ready");
  if (!determinate && stage === "build_surface") {
    const depthMaps = Number(counters.depth_maps);
    const imageCount = Number(counters.image_count || status.image_count);
    if (Number.isFinite(depthMaps) && depthMaps > 0 && Number.isFinite(imageCount) && imageCount > 0) {
      completed = depthMaps;
      total = legacyDenseTotal(status, progress, depthMaps, imageCount);
      unit = "depth maps";
      hasCounts = true;
      stagePercent = completed / total * 100;
      determinate = true;
    }
  }
  return {
    determinate,
    percent: determinate ? Math.max(0, Math.min(100, trustedModel ? stagePercent : completed / total * 100)) : null,
    completed: hasCounts ? Math.max(0, completed) : null,
    total: hasCounts ? Math.max(1, total) : null,
    hasCounts,
    unit
  };
}

function progressEnvelope(status, progress, trustedModel) {
  const jobId = String(status.job_id || "pending");
  const terminalAccepted = ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(effectiveProductStatus(status));
  const rawPercent = Number(progress.percent);
  const currentStage = canonicalProgressStage(progress.overall_stage || progress.current_stage || status.stage || "ready");
  const currentIndex = progressStageIndex(currentStage);
  const previous = state.progressEnvelope.get(jobId) || { percent: 0, stageIndex: -1 };
  const eligiblePercent = trustedModel && Number.isFinite(rawPercent) ? Math.max(0, Math.min(100, rawPercent)) : null;
  const percent = terminalAccepted ? 100 : eligiblePercent === null ? previous.percent : Math.max(previous.percent, eligiblePercent);
  const stageIndex = Math.max(previous.stageIndex, currentIndex);
  const next = { percent, stageIndex };
  state.progressEnvelope.set(jobId, next);
  return next;
}

function progressElapsedSeconds(status, progress) {
  const reported = Number(progress.elapsed_seconds);
  if (!status.running || !status.started_at) return Number.isFinite(reported) ? Math.max(0, reported) : 0;
  const startedAt = Date.parse(status.started_at);
  const wallClock = Number.isFinite(startedAt) ? Math.max(0, (Date.now() - startedAt) / 1000) : 0;
  return Math.max(Number.isFinite(reported) ? reported : 0, wallClock);
}

function etaConfidenceLabel(progress, trustedModel) {
  if (!trustedModel) return "Legacy estimate withheld";
  const basis = String(progress.eta_basis || "unavailable").toLowerCase();
  const confidence = String(progress.confidence || "unavailable").toLowerCase();
  if (basis.startsWith("measured")) return `Measured stage pace${confidence !== "unavailable" ? ` · ${humanize(confidence)} confidence` : ""}`;
  if (basis.includes("planning")) return `Planning range${confidence !== "unavailable" ? ` · ${humanize(confidence)} confidence` : ""}`;
  return "Learning from this stage";
}

function progressMetadataValue(name, value) {
  if (value === null || value === undefined || value === "") return "";
  if (typeof value !== "object" || Array.isArray(value)) return typeof value === "boolean" ? (value ? "Active" : "Inactive") : String(value);

  const completedBytes = Number(value.completed_bytes ?? value.bytes_done ?? value.bytes_verified);
  const totalBytes = Number(value.total_bytes ?? value.bytes_total);
  const completedUnits = Number(value.completed_units ?? value.completed ?? value.files_done ?? value.files_verified);
  const totalUnits = Number(value.total_units ?? value.total ?? value.files_total ?? value.total_files);
  const unit = String(value.unit || ((value.files_done !== undefined || value.files_verified !== undefined || value.files_total !== undefined || value.total_files !== undefined) ? "files" : "items"));
  const parts = [];
  const status = value.status ?? value.state ?? value.mode ?? value.label;
  if (status !== null && status !== undefined && status !== "") parts.push(humanize(String(status)));
  if (Number.isFinite(completedBytes) && Number.isFinite(totalBytes) && totalBytes > 0) {
    parts.push(`${formatBytes(Math.max(0, completedBytes))} of ${formatBytes(totalBytes)}`);
  } else if (Number.isFinite(completedUnits) && Number.isFinite(totalUnits) && totalUnits > 0) {
    parts.push(`${Math.max(0, completedUnits).toLocaleString()} of ${totalUnits.toLocaleString()} ${unit}`);
  } else if (Number.isFinite(Number(value.hits)) || Number.isFinite(Number(value.misses))) {
    const hits = Math.max(0, Number(value.hits) || 0);
    const misses = Math.max(0, Number(value.misses) || 0);
    parts.push(`${hits.toLocaleString()} hit${hits === 1 ? "" : "s"} · ${misses.toLocaleString()} miss${misses === 1 ? "" : "es"}`);
  } else if (typeof value.hit === "boolean") {
    parts.push(value.hit ? "Hit" : "Miss");
  } else if (Number.isFinite(Number(value.artifact_count)) && Number(value.artifact_count) >= 0) {
    const artifactCount = Number(value.artifact_count);
    parts.push(`${artifactCount.toLocaleString()} artifact${artifactCount === 1 ? "" : "s"}`);
  } else if (value.id) {
    parts.push("Available");
  }
  if (!parts.length) {
    const detail = value.message ?? value.detail ?? value.name ?? value.path;
    if (detail !== null && detail !== undefined && detail !== "") parts.push(String(detail));
  }
  return parts.slice(0, 2).join(" · ");
}

function progressMetadataEntries(progress) {
  const entries = [];
  const currentItem = progress.current_item;
  if (currentItem !== null && currentItem !== undefined && currentItem !== "") {
    const value = typeof currentItem === "object" && !Array.isArray(currentItem)
      ? currentItem.label ?? currentItem.name ?? currentItem.path ?? currentItem.message
      : currentItem;
    if (value !== null && value !== undefined && value !== "") entries.push(["Current item", String(value)]);
  }
  [["checkpoint", "Saved surface"], ["cache", "Cache"]].forEach(([key, label]) => {
    const value = progressMetadataValue(key, progress[key]);
    if (value) entries.push([label, value]);
  });
  return entries;
}

function renderProgress(status) {
  observeEngineEvidence(status);
  const progress = status.progress || {};
  const trustedModel = progress.schema === "dronestrata.build-progress/v2" || Number(progress.model_version) >= 2;
  const envelope = progressEnvelope(status, progress, trustedModel);
  const overallDeterminate = (trustedModel && progress.overall_determinate !== false) || (!status.running && envelope.percent >= 100);
  const percent = envelope.percent;
  const percentLabel = `${percent.toFixed(percent % 1 ? 1 : 0)}%`;
  $("progressPercent").textContent = overallDeterminate ? percentLabel : status.running && trustedModel && percent > 0 ? `At least ${percentLabel}` : status.running ? "In progress" : percent >= 100 ? "100%" : "Stopped";
  $("progressFill").className = "progressFill";
  $("progressFill").style.width = `${percent}%`;
  if (overallDeterminate) {
    $("buildProgressTrack").setAttribute("aria-valuenow", String(Math.round(percent)));
    $("buildProgressTrack").removeAttribute("aria-valuetext");
  } else {
    $("buildProgressTrack").removeAttribute("aria-valuenow");
    $("buildProgressTrack").setAttribute("aria-valuetext", status.running && trustedModel && percent > 0 ? `At least ${percentLabel} complete; current stage progress is being measured` : status.running ? "Overall workflow is in progress; measured percentage is not available" : "Build stopped");
  }
  $("progressEta").textContent = trustedModel
    ? progress.estimate_label || (status.running ? "Time remaining unavailable" : `Finished after ${formatDuration(progress.elapsed_seconds)}`)
    : status.running ? "Time remaining unavailable" : `Elapsed ${formatDuration(progress.elapsed_seconds)}`;
  $("progressElapsed").textContent = `Elapsed ${formatDuration(progressElapsedSeconds(status, progress))}`;
  $("progressConfidence").textContent = etaConfidenceLabel(progress, trustedModel);
  const evidence = stageEvidence(progress, status);
  $("stageProgressLabel").textContent = progress.current_label || humanize(progress.current_stage || status.stage || "Processing");
  const stageTrack = $("stageProgressTrack");
  const stageFill = $("stageProgressFill");
  if (evidence.determinate) {
    const stagePercent = evidence.percent;
    $("stageProgressValue").textContent = evidence.hasCounts ? `${Math.min(evidence.completed, evidence.total).toLocaleString()} of ${evidence.total.toLocaleString()} ${evidence.unit}` : `${stagePercent.toFixed(stagePercent % 1 ? 1 : 0)}% of stage`;
    stageFill.className = "progressFill";
    stageFill.style.width = `${stagePercent}%`;
    stageTrack.setAttribute("aria-valuenow", String(Math.round(stagePercent)));
    stageTrack.setAttribute("aria-valuetext", $("stageProgressValue").textContent);
  } else {
    $("stageProgressValue").textContent = status.running ? "Measuring activity" : "No further processing";
    stageFill.className = `progressFill${status.running ? " indeterminate" : ""}`;
    stageFill.style.width = status.running ? "35%" : "0";
    stageTrack.removeAttribute("aria-valuenow");
    stageTrack.setAttribute("aria-valuetext", $("stageProgressValue").textContent);
  }
  $("progressDetail").textContent = userFacingRunMessage(progress.detail || status.message) || "Waiting for engine evidence.";
  const counters = progress.counters || {};
  const labels = {
    source_images: "Source photos",
    working_images: "Prepared photos",
    registered_images: "Registered photos",
    planned_pairs: "Planned pairs",
    matched_pairs: "Matched pairs",
    oriented_images: "Oriented photos",
    geo_images: "Referenced photos",
    photometric_depth_views: "Photo-depth views",
    geometric_depth_views: "Geometry-checked views",
    depth_views_ready: "Stereo views ready",
    depth_products: "Depth products",
    dense_tiles: "Surface tiles"
  };
  const counterOrder = [
    "source_images", "registered_images", "depth_views_ready", "photometric_depth_views",
    "geometric_depth_views", "matched_pairs", "geo_images", "dense_tiles", "depth_products",
    "planned_pairs", "oriented_images", "working_images"
  ];
  const counterEntries = counterOrder
    .filter((key, index) => Number(counters[key]) > 0 && !(key === "working_images" && Number(counters.source_images) > 0) && counterOrder.indexOf(key) === index)
    .slice(0, 6)
    .map((key) => [labels[key] || humanize(key), counters[key]]);
  $("liveCounters").innerHTML = [...counterEntries, ...progressMetadataEntries(progress)].slice(0, 9)
    .map(([label, value]) => `<span>${escapeHtml(label)}<strong>${escapeHtml(value)}</strong></span>`).join("");
  renderStageTrack(progress.current_stage || status.stage || "ready", envelope.stageIndex);
  renderEngineActivity(status);
}

function engineEvidenceSignature(status) {
  const progress = status.progress || {};
  const events = Array.isArray(status.events) ? status.events : [];
  const latest = events.length ? events[events.length - 1] : {};
  const counters = Object.entries(progress.counters || {}).sort(([left], [right]) => left.localeCompare(right));
  return JSON.stringify({
    job: status.job_id || "pending",
    running: Boolean(status.running),
    status: status.status || "",
    stage: progress.current_stage || status.stage || "",
    message: status.message || "",
    percent: Number(progress.percent || 0),
    detail: progress.detail || "",
    current_item: progress.current_item || null,
    checkpoint: progress.checkpoint || null,
    cache: progress.cache || null,
    stage_timings_seconds: progress.stage_timings_seconds || null,
    counters,
    event_count: events.length,
    latest_event: [latest.timestamp || "", latest.stage || "", latest.message || ""]
  });
}

function observeEngineEvidence(status) {
  if (!status || !status.running) return;
  const now = Date.now();
  const jobId = String(status.job_id || "pending");
  const signature = engineEvidenceSignature(status);
  if (state.mapActivityJobId !== jobId) {
    state.mapActivityJobId = jobId;
    state.mapActivitySignature = "";
    state.lastEngineActivityAt = now;
  }
  if (signature !== state.mapActivitySignature) {
    state.mapActivitySignature = signature;
    state.lastEngineActivityAt = now;
  }
}

function mapSnapshotOrder(status) {
  const revision = Number(status && status.revision);
  const observedAt = Date.parse((status && (status.updated_at || status.observed_at)) || (status && status.progress && status.progress.observed_at) || "");
  const elapsed = Number(status && status.progress && status.progress.elapsed_seconds);
  return {
    revision: Number.isFinite(revision) ? revision : null,
    observedAt: Number.isFinite(observedAt) ? observedAt : null,
    elapsed: Number.isFinite(elapsed) ? elapsed : null
  };
}

function adoptMapSnapshot(status) {
  if (!status) return false;
  const jobId = String(status.job_id || "idle");
  const selectedJobId = state.selectedRunId ? String(state.selectedRunId) : null;
  const liveJobId = state.liveMap && state.liveMap.job_id ? String(state.liveMap.job_id) : null;
  // A status request started for the previous run may resolve after a new run
  // has already been adopted. Keep it as history instead of replacing the live
  // worker snapshot with a response from the superseded job.
  if (selectedJobId && liveJobId === selectedJobId && jobId !== selectedJobId) return false;
  const incoming = mapSnapshotOrder(status);
  const previous = state.mapSnapshotOrder.get(jobId);
  if (previous) {
    if (incoming.revision !== null && previous.revision !== null && incoming.revision < previous.revision) return false;
    if (incoming.revision === null || previous.revision === null) {
      if (incoming.observedAt !== null && previous.observedAt !== null && incoming.observedAt < previous.observedAt) return false;
      if (incoming.observedAt === null && previous.observedAt === null && incoming.elapsed !== null && previous.elapsed !== null && incoming.elapsed < previous.elapsed) return false;
    }
  }
  state.mapSnapshotOrder.set(jobId, {
    revision: incoming.revision ?? (previous && previous.revision) ?? null,
    observedAt: Math.max(incoming.observedAt ?? 0, (previous && previous.observedAt) ?? 0) || null,
    elapsed: Math.max(incoming.elapsed ?? 0, (previous && previous.elapsed) ?? 0) || null
  });
  state.liveMap = status;
  if (!state.selectedRunId || state.selectedRunId === status.job_id) state.map = status;
  return true;
}

function recordMapTransport(healthy) {
  state.mapTransportHealthy = Boolean(healthy);
  if (healthy) state.lastMapResponseAt = Date.now();
}

function renderEngineActivity(status) {
  const panel = $("engineActivity");
  if (!panel) return;
  const running = Boolean(status && status.running);
  panel.hidden = !running;
  if (!running) return;
  const now = Date.now();
  const evidenceAge = Math.max(0, now - (state.lastEngineActivityAt || now));
  const responseAge = Math.max(0, now - (state.lastMapResponseAt || now));
  const title = $("engineActivityTitle");
  const detail = $("engineActivityDetail");
  if (state.mapTransportHealthy === false) {
    panel.className = "engineActivity connectionLost";
    title.textContent = "Status connection interrupted";
    detail.textContent = `DroneStrata is retrying the local status connection${state.lastMapResponseAt ? `; the last response was ${formatDuration(responseAge / 1000)} ago` : ""}. The build has not been marked failed.`;
    return;
  }
  if (evidenceAge >= MAP_STALL_REVIEW_MS) {
    panel.className = "engineActivity quiet review";
    title.textContent = "Engine connected, no new evidence yet";
    detail.textContent = `The local service is responding, but this stage has produced no new measured progress for ${formatDuration(evidenceAge / 1000)}. Long surface and mosaic steps can be quiet; Processing activity remains available for review.`;
    return;
  }
  if (evidenceAge >= MAP_QUIET_NOTICE_MS) {
    panel.className = "engineActivity quiet";
    title.textContent = "Long compute still connected";
    detail.textContent = `The local service is responding. Last new engine evidence: ${formatDuration(evidenceAge / 1000)} ago. Quiet periods are normal during dense surface work.`;
    return;
  }
  panel.className = "engineActivity active";
  title.textContent = "Engine activity confirmed";
  detail.textContent = evidenceAge < 5000 ? "New stage evidence received just now." : `Last new stage evidence: ${formatDuration(evidenceAge / 1000)} ago.`;
}

function renderStageTrack(currentStage, achievedIndex = null) {
  const canonical = canonicalProgressStage(currentStage);
  const rawIndex = progressStageIndex(canonical);
  const currentIndex = rawIndex >= 0 ? rawIndex : 0;
  const activeIndex = Number.isInteger(achievedIndex) ? Math.max(currentIndex, achievedIndex) : currentIndex;
  $("stageTrack").innerHTML = stageDefinitions.map(([key, label], index) => {
    const active = index === activeIndex;
    const done = index < activeIndex;
    return `<li class="${active ? "active" : done ? "done" : ""}"${active ? ' aria-current="step"' : ""}><span>${String(index + 1).padStart(2, "0")}</span><strong>${escapeHtml(label)}</strong></li>`;
  }).join("");
}

function renderEvents(events) {
  const visible = (events || []).slice(-80).reverse();
  $("eventCount").textContent = visible.length ? `(${visible.length})` : "";
  $("eventList").innerHTML = visible.map((event) => {
    const time = event.timestamp ? new Date(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "";
    return `<li class="${escapeHtml(event.level || "info")}"><span>${escapeHtml(time)}</span><span>${escapeHtml(event.stage || "engine")}</span><strong>${escapeHtml(event.message || "")}</strong></li>`;
  }).join("") || `<li><span></span><span>ready</span><strong>No engine events yet.</strong></li>`;
}

function durableActiveRun() {
  const id = state.selectedRunId || (state.map || {}).job_id || (state.project || {}).active_run_id;
  return state.runs.find((run) => run.run_id === id) || null;
}

function effectiveProductStatus(status) {
  const run = durableActiveRun();
  if (run && ["accepted", "accepted_with_override"].includes(run.product_status)) return run.product_status;
  return status.product_status || (status.product && status.product.state) || (run && run.product_status) || "not_published";
}

function renderMapStatus(status) {
  state.map = status || {};
  const durable = durableActiveRun();
  const historicalSelection = Boolean(durable && state.selectedRunId && state.selectedRunId !== status.job_id);
  const useDurable = Boolean(durable && (historicalSelection || (!status.running && (
    !status.job_id || status.status === "idle" || durable.product_status !== status.product_status || durable.status === "interrupted"
  ))));
  const display = useDurable ? {
    ...status,
    job_id: durable.run_id,
    running: false,
    status: durable.status,
    stage: durable.stage || status.stage,
    message: durable.message,
    finished_at: durable.finished_at || status.finished_at,
    product_status: durable.product_status,
    product: durable.product,
    progress: durable.progress || status.progress,
    events: durable.events || status.events,
    qa_failures: durable.qa_failures || status.qa_failures,
    overrideable_failures: durable.overrideable_failures || status.overrideable_failures,
    failure: durable.failure || status.failure,
    memory_safety: durable.memory_safety || status.memory_safety,
    restart_support: durable.restart_support || status.restart_support
  } : status;
  state.map = display;
  const hasRun = Boolean(display.job_id || (state.project && state.project.active_run_id));
  const running = Boolean(display.running);
  const productStatus = effectiveProductStatus(display);
  $("buildBand").hidden = !hasRun;
  $("stopBuildButton").hidden = !isBuildRunning();
  const stopRequested = Boolean((state.liveMap || {}).stop_requested || display.stop_requested);
  $("stopBuildButton").disabled = stopRequested;
  $("stopBuildButton").querySelector("span").textContent = stopRequested ? "Stopping" : "Stop";
  $("stopBuildButton").title = running ? "Stop this build" : "Stop the active build before changing projects or photos";
  $("buildMessage").textContent = userFacingRunMessage(display.message) || (running ? "Processing the selected photo set." : "Run evidence is available.");
  setBadge($("buildStateBadge"), running ? humanize(display.stage || "running") : humanize(display.status || productStatus), running ? "running" : productTone(productStatus !== "not_published" ? productStatus : display.status));
  renderProgress(display);
  renderEvents(display.events || []);
  renderWorkspaceMutations();
  renderBuildAvailability();

  const terminal = ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(productStatus)
    || ["action_required", "failed", "rejected", "stopped", "interrupted", "memory_safety_stopped"].includes(String(display.status || "").toLowerCase());
  $("resultsBand").hidden = !terminal;
  if (running) updateWorkflow("build");
  else if (terminal) updateWorkflow("review");
  else if (state.inspection) updateWorkflow("preflight");
  if (terminal) renderProduct(display, productStatus);
}

function productTone(status) {
  if (status === "accepted") return "accepted";
  if (status === "accepted_with_override") return "override";
  if (status === "unreferenced") return "unreferenced";
  if (status === "action_required" || status === "preflight_stopped") return "warn";
  if (["rejected", "invalid", "failed"].includes(status)) return "rejected";
  if (["interrupted", "stopped", "memory_safety_stopped"].includes(status)) return "warn";
  return "neutral";
}

function isResourceFailure(failure) {
  if (!failure || typeof failure !== "object") return false;
  const category = String(failure.category || "").toLowerCase();
  const code = String(failure.code || "").toLowerCase();
  return ["resource", "resource_preflight", "capacity"].includes(category)
    || ["memory_preflight", "memory_safety", "disk_preflight", "resource_preflight", "capacity", "insufficient_memory"].some((token) => code.includes(token));
}

function pipelineFailureFor(status, run, product) {
  const explicit = status.failure || run.failure;
  if (explicit && typeof explicit === "object") {
    const geometry = explicit.evidence || {};
    if (explicit.code === "dense_mvs_source_geometry_insufficient" && geometry.unusable_footprint_count > 0
        && /^\d+ registered photos have fewer than two usable stereo source views/.test(explicit.message || "")) {
      const count = geometry.unusable_footprint_count;
      const weak = geometry.images_below_two_sources;
      const total = geometry.registered_image_count;
      const photoCount = Number.isInteger(total) && total >= count ? `${count} of ${total}` : `${count}`;
      const message = `Footprint projection failed for ${photoCount} registered photos.`;
      const actions = [{ code: "review_camera_poses", label: "Inspect the listed camera poses and georeference residuals" }];
      return { ...explicit, schema: "dronestrata.pipeline-failure/v1",
        summary: "Dense reconstruction could not verify the source-view geometry.",
        message: weak > 0 ? `${message} ${explicit.message}` : message,
        actions: weak > 0 ? actions.concat(explicit.actions || []) : actions };
    }
    return { ...explicit, schema: "dronestrata.pipeline-failure/v1" };
  }
  const terminalStatus = String(status.status || run.status || "").toLowerCase();
  const memorySafety = status.memory_safety || run.memory_safety;
  if (terminalStatus === "memory_safety_stopped" && memorySafety && typeof memorySafety === "object") {
    return {
      schema: "dronestrata.pipeline-failure/v1",
      status: "action_required",
      category: "resource",
      code: memorySafety.code || "memory_safety_stop",
      stage: memorySafety.stage || status.stage || run.stage || "prepare_dataset",
      summary: "Build stopped safely before memory exhaustion",
      message: memorySafety.message || status.message || run.message,
      retryable: memorySafety.retryable !== false,
      overrideable: false,
      evidence: {
        reason_code: memorySafety.reason_code,
        stage_label: memorySafety.stage_label,
        diagnostic: memorySafety.diagnostic,
        stopped_at: memorySafety.stopped_at
      },
      actions: [
        { code: "expert", label: "Adjust settings" },
        { code: "retry", label: "Retry build" }
      ]
    };
  }
  const qa = (product && product.qa) || run.qa || {};
  const legacyResource = mergeFailures(qa.failures || [], status.qa_failures || [], run.qa_failures || [], run.overrideable_failures || [])
    .find((failure) => isResourceFailure(failure));
  if (legacyResource) {
    return {
      ...legacyResource,
      schema: "dronestrata.pipeline-failure/v1",
      category: "resource_preflight",
      stage: legacyResource.stage || status.stage || run.stage || "build_orthomosaic",
      summary: legacyResource.summary || "This build exceeds the safe local resource budget",
      retryable: legacyResource.retryable !== false,
      overrideable: false
    };
  }
  if (!["failed", "action_required"].includes(terminalStatus)) return null;
  return {
    schema: "dronestrata.pipeline-failure/v1",
    category: terminalStatus === "action_required" ? "operator_action" : "unexpected",
    code: "legacy_pipeline_failure",
    stage: status.stage || run.stage || "prepare_dataset",
    summary: userFacingRunMessage(status.message || run.message) || "The build could not continue",
    message: userFacingRunMessage(status.message || run.message) || "Review the preserved activity and retry when ready.",
    retryable: true,
    overrideable: false,
    evidence: {},
    actions: []
  };
}

function diagnosticIssueFor(productStatus, pipelineFailure, status, run, product) {
  if (pipelineFailure) return pipelineFailure;
  if (!["rejected", "invalid", "unreferenced"].includes(productStatus)) return null;
  const qa = (product && product.qa) || run.qa || {};
  const issue = mergeFailures(
    qa.failures || [],
    status.qa_failures || [],
    run.qa_failures || [],
    status.overrideable_failures || [],
    run.overrideable_failures || []
  )[0];
  if (!issue || typeof issue !== "object") return null;
  return {
    ...issue,
    schema: "dronestrata.diagnostic-issue/v1",
    category: issue.category || "quality",
    stage: issue.stage || status.stage || run.stage || "inspect_outputs"
  };
}

function retryAllowedFor(status, run, product) {
  const failure = pipelineFailureFor(status || {}, run || {}, product || {});
  return !failure || failure.retryable !== false;
}

function resumeAvailableFor(status, run) {
  const support = resumeSupportFor(status, run);
  return support.supported === true && support.mode === "resume_post_dense";
}

function resumeSupportFor(status, run) {
  const statusId = String((status && (status.job_id || status.run_id)) || "");
  const runId = String((run && (run.run_id || run.job_id)) || "");
  if (status && status.restart_support && (!statusId || !runId || statusId === runId)) {
    return status.restart_support;
  }
  return (run && run.restart_support) || {};
}

function noisyFailureEvidenceKey(key) {
  const normalized = String(key || "").toLowerCase();
  return normalized === "output_tail" || normalized.endsWith("_output_tail");
}

function formatEvidencePercent(value) {
  const percent = Number(value) * 100;
  if (!Number.isFinite(percent)) return "";
  const digits = Math.abs(percent - Math.round(percent)) < 0.05 ? 0 : 1;
  return `${percent.toFixed(digits)}%`;
}

function finiteEvidenceNumber(...values) {
  for (const value of values) {
    if (value === null || value === undefined || value === "") continue;
    const number = Number(value);
    if (Number.isFinite(number)) return number;
  }
  return null;
}

function formatFailureEvidence(key, value, depth = 0) {
  if (value === null || value === undefined || value === "") return "";
  if (noisyFailureEvidenceKey(key)) return "";
  const normalizedKey = String(key || "");
  if (normalizedKey.endsWith("_bytes") && Number.isFinite(Number(value))) return formatBytes(Number(value));
  if (normalizedKey.endsWith("_m") && Number.isFinite(Number(value))) return `${Number(value).toFixed(3).replace(/0+$/, "").replace(/\.$/, "")} m`;
  if (normalizedKey.toLowerCase().includes("fraction") && Number.isFinite(Number(value)) && Number(value) >= 0 && Number(value) <= 1) return formatEvidencePercent(value);
  if (Array.isArray(value)) {
    const structured = value.some((item) => item && typeof item === "object");
    return value
      .map((item) => formatFailureEvidence(key, item, depth + 1))
      .filter(Boolean)
      .join(structured ? "; " : " x ");
  }
  if (typeof value === "object") {
    for (const preferredKey of ["message", "summary", "detail", "label"]) {
      const preferred = value[preferredKey];
      if (preferred !== null && preferred !== undefined && preferred !== "") {
        return formatFailureEvidence(preferredKey, preferred, depth + 1);
      }
    }
    if (depth >= 3) return "";
    return Object.entries(value)
      .map(([nestedKey, nestedValue]) => {
        const formatted = formatFailureEvidence(nestedKey, nestedValue, depth + 1);
        return formatted ? `${humanize(nestedKey)}: ${formatted}` : "";
      })
      .filter(Boolean)
      .join("; ");
  }
  return String(value);
}

function formatUnsupportedBounds(evidence) {
  const local = Array.isArray(evidence.unsupported_bbox_local_map_xy)
    ? evidence.unsupported_bbox_local_map_xy.map(Number)
    : [];
  if (local.length === 4 && local.every(Number.isFinite)) {
    const coordinate = (value) => value.toLocaleString(undefined, { maximumFractionDigits: 2 });
    return `x ${coordinate(local[0])} to ${coordinate(local[2])} m · y ${coordinate(local[1])} to ${coordinate(local[3])} m (local DSM)`;
  }
  const pixel = Array.isArray(evidence.unsupported_bbox_pixel)
    ? evidence.unsupported_bbox_pixel.map(Number)
    : [];
  if (pixel.length === 4 && pixel.every(Number.isFinite)) {
    return `pixels [${pixel[0]}, ${pixel[1]}] to [${pixel[2]}, ${pixel[3]}] (maximum exclusive)`;
  }
  return "";
}

function targetedInfillPlanFor(failure, evidence) {
  const source = evidence && typeof evidence === "object" && !Array.isArray(evidence) ? evidence : {};
  const softwareRecovery = source.software_recovery && typeof source.software_recovery === "object"
    ? source.software_recovery
    : {};
  if (["available", "in_progress"].includes(String(softwareRecovery.state || ""))) return null;
  const context = failure && failure.context && typeof failure.context === "object" && !Array.isArray(failure.context)
    ? failure.context
    : {};
  const measurement = source.dsm_support_measurement && typeof source.dsm_support_measurement === "object"
    ? source.dsm_support_measurement
    : {};
  const candidates = [
    source.targeted_infill_plan,
    measurement.targeted_infill_plan,
    context.targeted_infill_plan,
    failure && failure.targeted_infill_plan
  ];
  return candidates.find((candidate) => (
    candidate && typeof candidate === "object" && !Array.isArray(candidate)
    && candidate.status === "plan_required"
  )) || null;
}

function targetedInfillEstimateText(plan) {
  if (!plan) return "";
  const estimate = plan.estimate && typeof plan.estimate === "object" ? plan.estimate : {};
  const masks = plan.source_masks && typeof plan.source_masks === "object" ? plan.source_masks : {};
  const parts = [];
  const photos = finiteEvidenceNumber(estimate.additional_photos);
  const minutes = finiteEvidenceNumber(estimate.capture_time_min);
  const batteries = finiteEvidenceNumber(estimate.battery_segments);
  const gaps = finiteEvidenceNumber(masks.material_component_count);
  if (photos !== null) parts.push(`${Math.round(photos).toLocaleString()} additional photos`);
  if (minutes !== null) parts.push(`${minutes.toFixed(1)} min capture`);
  if (batteries !== null) parts.push(`${Math.max(0, Math.round(batteries))} battery segment${Math.round(batteries) === 1 ? "" : "s"}`);
  if (gaps !== null) {
    const target = plan.plan_type === "fixed_domain_alignment_evidence" ? "target strip" : "mapped gap";
    parts.push(`${Math.round(gaps)} ${target}${Math.round(gaps) === 1 ? "" : "s"}`);
  }
  return parts.join(" · ");
}

function prioritizedFailureEvidenceEntries(failure, evidence) {
  const source = evidence && typeof evidence === "object" && !Array.isArray(evidence) ? evidence : {};
  const nestedPreflight = source.coverage_preflight || source.dsm_coverage_preflight;
  const preflight = nestedPreflight && typeof nestedPreflight === "object" && !Array.isArray(nestedPreflight)
    ? nestedPreflight
    : {};
  const coverageEvidence = failure.code === "ortho.coverage_recovery_available" || Object.keys(preflight).length > 0;
  const entries = [];
  const consumed = new Set();
  const add = (label, value, keys = []) => {
    if (value === null || value === undefined || value === "") return;
    entries.push([label, String(value)]);
    keys.forEach((key) => consumed.add(key));
  };

  if (failure.code === "dense_mvs_source_geometry_insufficient") {
    const action = (failure.actions || []).find((item) => item && item.label);
    if (action) add("Next step", action.label);
    for (const [label, key] of [["Unprojectable photos", "unusable_footprints"],
                                 ["Photos with too few stereo partners", "images_below_two_source_names"]]) {
      if (Array.isArray(source[key]) && source[key].length) add(label, source[key].join(", "), [key]);
    }
  }
  if (coverageEvidence) {
    consumed.add("coverage_preflight");
    consumed.add("dsm_coverage_preflight");
    const selectedCoverage = finiteEvidenceNumber(
      preflight.selected_max_achievable_coverage_fraction,
      preflight.initial_max_achievable_coverage_fraction
    );
    const requiredCoverage = finiteEvidenceNumber(preflight.required_coverage_fraction, source.required_coverage_fraction);
    const selectedFill = finiteEvidenceNumber(
      preflight.selected_fill_distance_m,
      preflight.initial_fill_distance_m,
      source.fill_distance_m
    );
    const coverageParts = [];
    if (selectedCoverage !== null) {
      coverageParts.push(`${formatEvidencePercent(selectedCoverage)}${selectedFill !== null ? ` at ${dsmFillLabel(selectedFill)} m fill` : ""}`);
    } else if (selectedFill !== null) {
      coverageParts.push(`${dsmFillLabel(selectedFill)} m fill selected`);
    }
    if (requiredCoverage !== null) coverageParts.push(`${formatEvidencePercent(requiredCoverage)} required`);
    add("Current coverage ceiling", coverageParts.join(" · "), ["required_coverage_fraction", "fill_distance_m", "fill_distance_mode"]);

    const recoveryCoverage = finiteEvidenceNumber(preflight.recovery_max_achievable_coverage_fraction);
    const recoveryFill = finiteEvidenceNumber(
      preflight.recovery_fill_distance_m,
      preflight.recommended_explicit_fill_distance_m
    );
    if (recoveryCoverage !== null || recoveryFill !== null) {
      const recoveryParts = [];
      if (recoveryCoverage !== null) {
        recoveryParts.push(`${formatEvidencePercent(recoveryCoverage)}${recoveryFill !== null ? ` at ${dsmFillLabel(recoveryFill)} m fill` : ""}`);
      } else if (recoveryFill !== null) {
        recoveryParts.push(`${dsmFillLabel(recoveryFill)} m fill diagnostic`);
      }
      if (recoveryCoverage !== null && requiredCoverage !== null) {
        recoveryParts.push(recoveryCoverage >= requiredCoverage ? "meets pre-render gate" : "below pre-render gate");
      }
      add("Diagnostic recovery", recoveryParts.join(" · "));
    }

    const recommended = dsmFillRetryAction(failure)
      || (Array.isArray(failure.actions) ? failure.actions.find((action) => action && action.label) : null);
    if (recommended && recommended.label) add("Recommended next attempt", recommended.label);

    const rawSupport = finiteEvidenceNumber(source.raw_support_fraction);
    const boundedSupport = finiteEvidenceNumber(source.bounded_support_fraction);
    if (rawSupport !== null || boundedSupport !== null) {
      const supportParts = [];
      if (rawSupport !== null) supportParts.push(`raw ${formatEvidencePercent(rawSupport)}`);
      if (boundedSupport !== null) supportParts.push(`bounded ${formatEvidencePercent(boundedSupport)}`);
      supportParts.push("registered-camera footprint domain");
      add("DSM support", supportParts.join(" · "), ["raw_support_fraction", "bounded_support_fraction"]);
    }

    const unsupportedCells = finiteEvidenceNumber(source.unsupported_within_footprint_cell_count);
    const unsupportedFraction = finiteEvidenceNumber(source.unsupported_within_footprint_fraction);
    if (unsupportedCells !== null || unsupportedFraction !== null) {
      const unsupportedParts = [];
      if (unsupportedCells !== null) unsupportedParts.push(`${Math.round(unsupportedCells).toLocaleString()} cells`);
      if (unsupportedFraction !== null) unsupportedParts.push(`${formatEvidencePercent(unsupportedFraction)} of camera footprint`);
      add("Unsupported area", unsupportedParts.join(" · "), ["unsupported_within_footprint_cell_count", "unsupported_within_footprint_fraction"]);
    }

    add("Unsupported bounds", formatUnsupportedBounds(source), [
      "unsupported_bbox_pixel",
      "unsupported_bbox_pixel_convention",
      "unsupported_bbox_local_map_xy",
      "unsupported_bbox_local_map_convention"
    ]);
  }

  const targetedInfill = targetedInfillPlanFor(failure, source);
  if (targetedInfill) {
    consumed.add("targeted_infill_plan");
    consumed.add("dsm_support_measurement");
    add("Targeted infill", targetedInfillEstimateText(targetedInfill));
    const precondition = targetedInfill.software_recovery_precondition;
    if (precondition && typeof precondition === "object") {
      add("Flight decision", precondition.message);
    }
  }

  add("Stage", humanize(failure.stage || source.stage || "unknown"), ["stage"]);
  const artifact = source.stage_result_path || source.process_log_path;
  add("Evidence artifact", shortPath(artifact), ["stage_result_path", "process_log_path"]);

  Object.entries(source).forEach(([key, value]) => {
    if (entries.length >= 8 || consumed.has(key)) return;
    const formatted = formatFailureEvidence(key, value);
    if (formatted) entries.push([key, formatted]);
  });
  return entries.slice(0, 8);
}

function completeMapCandidateExists(product) {
  const artifacts = product && product.artifacts || {};
  return Boolean(artifacts.ortho && artifacts.ortho.path && artifacts.dsm && artifacts.dsm.path);
}

function rasterPreflightStopped(productStatus, failure, product) {
  if (!failure || completeMapCandidateExists(product) || ["accepted", "accepted_with_override"].includes(productStatus)) return false;
  const category = String(failure.category || "").toLowerCase();
  const evidence = failure.evidence && typeof failure.evidence === "object" && !Array.isArray(failure.evidence) ? failure.evidence : {};
  const coveragePreflight = evidence.coverage_preflight || evidence.dsm_coverage_preflight;
  const coverageDecisionStopped = failure.code === "ortho.coverage_recovery_available"
    || (coveragePreflight && typeof coveragePreflight === "object" && coveragePreflight.render_warranted === false);
  return ["quality_preflight", "resource_preflight", "capacity"].includes(category)
    || coverageDecisionStopped
    || (category.includes("preflight") && canonicalProgressStage(failure.stage || "") === "build_orthomosaic");
}

function recoveryActionNotes(failure, savedSurface, resumeSupport = {}) {
  const notes = [];
  const fillRetry = dsmFillRetryAction(failure);
  const savedDepthRepair = savedSurface && resumeSupport.recovery_mode === "saved_depth_candidate";
  const repeatsIncompleteSurface = savedSurface && resumeSupport.recovery_mode === "repeat_incomplete_surface";
  if (savedSurface && fillRetry) {
    notes.push(`${dsmFillLabel(fillRetry.dsm_fill_distance_m)} m DSM fill is available for this attempt only. It may recover unsupported gaps but can reduce local surface fidelity; all final QA and locked baseline gates still apply.`);
  }
  if (savedSurface) {
    notes.push(
      savedDepthRepair
        ? "Repair first verifies every saved photo, camera, georeference, depth, and normal artifact. If the workspace is intact and spatial support repeats the failure, it runs conservative three-view fusion, DSM, orthomosaic, and QA without repeating camera solving or depth estimation."
        : repeatsIncompleteSurface
          ? String(resumeSupport.reason || "This saved surface already failed spatial support and has no verified depth products for repair. Retrying is available as an expert choice and is expected to reproduce the failure.")
          : "Resume verifies and reuses the saved georeferenced camera solution and dense surface, then reruns dense-cloud filtering, DSM, orthomosaic, and QA. It is faster, but unchanged inputs and settings can reproduce the same check."
    );
  }
  if (failure.retryable !== false) {
    notes.push("Rebuild starts from the source photos and reruns alignment, georeferencing, dense reconstruction, DSM, orthomosaic, and QA. It takes longer and keeps this run unchanged.");
  }
  const targetedInfill = targetedInfillPlanFor(failure, failure && failure.evidence);
  if (targetedInfill) {
    const estimate = targetedInfillEstimateText(targetedInfill);
    notes.push(`Targeted infill is a field fallback only after saved-depth repair and justified rebuild recovery are exhausted${estimate ? `: ${estimate}` : ""}. Review terrain, obstacles, airspace, weather, and battery reserve before route export.`);
  }
  notes.push("Adjust settings changes only the next attempt. No quality or resource override is applied unless you explicitly choose it.");
  return notes;
}

function renderPipelineFailure(status, run, product) {
  const failure = pipelineFailureFor(status, run, product);
  const panel = $("pipelineFailure");
  panel.hidden = !failure;
  if (!failure) return;
  const resource = isResourceFailure(failure);
  const savedSurface = resumeAvailableFor(status, run);
  const resumeSupport = resumeSupportFor(status, run);
  const preflightStopped = rasterPreflightStopped(effectiveProductStatus(status), failure, product);
  const category = String(failure.category || "").toLowerCase();
  const quality = ["qa", "quality", "quality_preflight", "quality_gate", "product_validation", "regression"].includes(category);
  const failed = !resource && !quality;
  panel.className = `failureResolution ${resource ? "resource" : failed ? "failed" : "rejected"}`;
  panel.querySelector("use").setAttribute("href", `#i-${resource ? "settings" : "alert"}`);
  $("failureKind").textContent = resource ? "Resource decision" : String(failure.category || "stage failure").replaceAll("_", " ");
  $("failureTitle").textContent = failure.summary || failure.message || "The build needs attention";
  const message = failure.message && failure.message !== failure.summary
    ? failure.message
    : preflightStopped
      ? savedSurface
        ? "Raster preflight stopped before a complete map candidate was rendered. The saved camera solution and dense surface remain available for a verified resume."
        : "Raster preflight stopped before a complete map candidate was rendered. No orthomosaic was published; a rebuild starts from the source photos."
    : resource
      ? "DroneStrata stopped before exceeding its safe local resource budget. Choose the next attempt; the previous evidence remains intact."
      : savedSurface
        ? "The failed stage remains preserved. Resume verifies the saved dense surface before continuing; Rebuild starts from photos."
        : "The failed stage remains preserved; rebuilding starts from the source photos.";
  $("failureMessage").textContent = userFacingRunMessage(message);

  const evidence = failure.evidence && typeof failure.evidence === "object" && !Array.isArray(failure.evidence)
    ? { ...failure.evidence }
    : {};
  ["estimated_bytes", "budget_bytes", "available_bytes", "recommended_resolution_m", "canvas_px", "exit_code"].forEach((key) => {
    if (failure[key] !== undefined && evidence[key] === undefined) evidence[key] = failure[key];
  });
  const evidenceEntries = prioritizedFailureEvidenceEntries(
    { ...failure, stage: failure.stage || status.stage || "unknown" },
    evidence
  );
  $("failureEvidence").innerHTML = evidenceEntries.map(([key, value]) => `<span>${escapeHtml(humanize(key))}<strong>${escapeHtml(value.slice(0, 260))}</strong></span>`).join("");

  const actionNotes = recoveryActionNotes(failure, savedSurface, resumeSupport);
  $("failureActionNotes").hidden = actionNotes.length === 0;
  $("failureActionNotes").innerHTML = actionNotes.map((note) => `<li>${escapeHtml(note)}</li>`).join("");

  const runId = run.run_id || status.job_id || "";
  const canResume = failure.retryable !== false && resumeAvailableFor(status, run);
  const fillRetry = canResume ? dsmFillRetryAction(failure) : null;
  const savedDepthRepair = canResume && !fillRetry && resumeSupport.recovery_mode === "saved_depth_candidate";
  const repeatsIncompleteSurface = canResume && resumeSupport.recovery_mode === "repeat_incomplete_surface";
  $("failureRetryButton").hidden = failure.retryable === false;
  $("failureRetryButton").disabled = isBuildRunning() || !runId;
  $("failureRetryButton").dataset.runId = runId;
  $("failureRetryButton").querySelector("span").textContent = canResume ? "Rebuild from photos" : "Retry build";
  $("failureRetryButton").title = "Start a new run from the source photos and repeat alignment, georeferencing, dense reconstruction, raster generation, and validation. This is the longest recovery path.";
  $("failureResumeButton").hidden = !canResume;
  $("failureResumeButton").disabled = isBuildRunning() || !runId;
  $("failureResumeButton").dataset.runId = runId;
  delete $("failureResumeButton").dataset.dsmFillDistance;
  delete $("failureResumeButton").dataset.recoveryAction;
  if (fillRetry) {
    const fillLabel = dsmFillLabel(fillRetry.dsm_fill_distance_m);
    $("failureResumeButton").dataset.dsmFillDistance = String(fillRetry.dsm_fill_distance_m);
    $("failureResumeButton").dataset.recoveryAction = fillRetry.code;
    $("failureResumeButton").querySelector("span").textContent = `Resume raster stages with ${fillLabel} m fill`;
    $("failureResumeButton").title = `Reuse the saved reconstruction and retry raster stages with DSM gaps filled up to ${fillLabel} m for this attempt only. QA and baseline gates remain unchanged.`;
  } else {
    $("failureResumeButton").querySelector("span").textContent = savedDepthRepair
      ? "Verify and repair from saved depths"
      : repeatsIncompleteSurface
        ? "Retry unchanged surface"
        : "Resume raster stages";
    $("failureResumeButton").title = savedDepthRepair
      ? "Verify every retained matching, camera, UTM georeferencing, depth, and normal artifact; retry the surface and run conservative fusion only if spatial support still fails."
      : repeatsIncompleteSurface
        ? String(resumeSupport.reason || "This saved surface already failed spatial support and has no verified depth products for repair. Retrying may reproduce the failure.")
      : "Verify and reuse the saved camera solution and dense surface, then rerun filtering, DSM, orthomosaic, and QA. Unchanged settings may reproduce this failure.";
  }
  $("failureGenericResumeButton").hidden = !canResume || !fillRetry;
  $("failureGenericResumeButton").disabled = isBuildRunning() || !runId;
  $("failureGenericResumeButton").dataset.runId = runId;
  $("failureGenericResumeButton").title = "Reuse the saved reconstruction with the currently selected settings instead of the attempt-specific recovery value.";
  $("failureExpertButton").disabled = isBuildRunning();
  $("failureExpertButton").title = "Review explicit settings for the next attempt. Opening settings does not start processing or accept a QA exception.";
}

function diagnosisValue(key, value) {
  if (value === null || value === undefined || value === "") return "Not measured";
  if (key.includes("fraction")) {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? `${(numeric * 100).toFixed(1)}%` : String(value);
  }
  if (key.includes("area_m2")) {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? `${numeric.toLocaleString(undefined, { maximumFractionDigits: 1 })} m2` : String(value);
  }
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") return value.toLocaleString();
  return humanize(String(value));
}

function renderDiagnostician(status, run, failure) {
  const panel = $("diagnosticianSection");
  const runId = run.run_id || status.job_id || "";
  panel.hidden = !failure || !runId;
  if (panel.hidden) return;
  const pending = state.diagnosisPending.has(runId);
  const diagnosis = state.diagnoses.get(runId);
  const error = state.diagnosisErrors.get(runId);
  $("diagnoseRunButton").dataset.runId = runId;
  $("diagnoseRunButton").disabled = pending || isBuildRunning();
  $("diagnoseRunButton").classList.toggle("is-busy", pending);
  $("diagnoseRunButton").querySelector("span").textContent = pending ? "Analyzing local evidence" : diagnosis ? "Refresh analysis" : "Analyze evidence";

  if (!diagnosis) {
    setBadge($("diagnosticianState"), pending ? "Analyzing" : error ? "Unavailable" : "Ready", pending ? "running" : error ? "warn" : "neutral");
    $("diagnosticianSummary").textContent = pending
      ? "Tracing registered cameras, depth integrity, surface recovery, support masks, and publication evidence."
      : error || "DroneStrata can trace this failure to measured local artifacts before recommending another processing attempt or flight.";
    $("diagnosticianFacts").innerHTML = "";
    $("diagnosticianInferences").innerHTML = "";
    $("diagnosticianUncertainties").innerHTML = "";
    $("diagnosticianEvidenceList").innerHTML = "";
    $("diagnosticianEvidenceCount").textContent = "";
    $("diagnosticianAction").textContent = "No processing action has been executed.";
    if (!pending && !error) window.setTimeout(() => requestRunDiagnosis(runId, true), 0);
    return;
  }

  const runtime = diagnosis.runtime || {};
  const sourceLabel = diagnosis.source === "local_model_validated_by_deterministic_policy" ? "Local model checked" : "Deterministic evidence";
  const diagnosisTone = diagnosis.classification === "pipeline_recoverable" ? "accepted" : "warn";
  setBadge($("diagnosticianState"), sourceLabel, diagnosisTone);
  $("diagnosticianSummary").textContent = String(diagnosis.summary || "Evidence analysis completed.");
  const measured = diagnosis.measured || {};
  const metrics = measured.metrics && typeof measured.metrics === "object" ? measured.metrics : {};
  const facts = [
    ["Classification", diagnosisValue("classification", diagnosis.classification)],
    ["Registered photos", diagnosisValue("registered_image_count", measured.registered_image_count)],
    ["Usable depth views", diagnosisValue("photometric_depth_view_count", measured.photometric_depth_view_count)],
    ["Saved-depth repair", diagnosisValue("saved_depth_recovery_status", measured.saved_depth_recovery_status)]
  ];
  Object.entries(metrics).slice(0, 4).forEach(([key, value]) => facts.push([humanize(key), diagnosisValue(key, value)]));
  $("diagnosticianFacts").innerHTML = facts.map(([label, value]) => `<div class="diagnosticianFact"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join("");
  const inferences = Array.isArray(diagnosis.inferred) ? diagnosis.inferred : [];
  $("diagnosticianInferences").innerHTML = inferences.map((item) => `<li>${escapeHtml(typeof item === "object" ? item.claim : item)}</li>`).join("") || "<li>No inference beyond measured policy rules.</li>";
  const uncertainties = Array.isArray(diagnosis.uncertainties) ? diagnosis.uncertainties : [];
  $("diagnosticianUncertainties").innerHTML = uncertainties.map((item) => `<li>${escapeHtml(item)}</li>`).join("") || "<li>No unresolved uncertainty for the recommended software action.</li>";
  const references = Array.isArray(diagnosis.artifact_references) ? diagnosis.artifact_references : [];
  $("diagnosticianEvidenceCount").textContent = references.length ? `(${references.length})` : "";
  $("diagnosticianEvidenceList").innerHTML = references.map((item) => `<li><code>${escapeHtml(item.path || "artifact")}</code> <span>${escapeHtml(String(item.sha256 || "").slice(0, 12))}</span></li>`).join("") || "<li>No versioned artifact reference is available.</li>";
  const action = diagnosis.recommended_action || {};
  const runtimeMessage = runtime.state === "suspended_for_processing"
    ? "The model stayed unloaded to preserve processing resources."
    : runtime.state === "configured_on_demand" || runtime.launch_mode === "managed_on_demand"
      ? "The verified local model loads only for analysis and unloads afterward."
      : "";
  $("diagnosticianAction").textContent = `Recommended: ${humanize(action.code || "inspect evidence")}. No processing action was executed. ${runtimeMessage}`;
}

async function requestRunDiagnosis(runId, quiet = false) {
  if (!runId || state.diagnosisPending.has(runId) || isBuildRunning()) return;
  state.diagnosisPending.add(runId);
  state.diagnosisErrors.delete(runId);
  renderProduct(state.map || {}, effectiveProductStatus(state.map || {}));
  try {
    const diagnosis = await api("/api/assistant/diagnose", { run_id: runId, use_model: true });
    state.diagnoses.set(runId, diagnosis);
  } catch (error) {
    state.diagnosisErrors.set(runId, `Local evidence analysis could not complete: ${error.message}`);
    if (!quiet) toast("Diagnosis unavailable", error.message, "warning", 7000);
  } finally {
    state.diagnosisPending.delete(runId);
    renderProduct(state.map || {}, effectiveProductStatus(state.map || {}));
  }
}

function renderProduct(status, productStatus) {
  const run = durableActiveRun() || {};
  const product = status.product || run.product || {};
  const hasSavedSurface = resumeAvailableFor(status, run);
  const resumeSupport = resumeSupportFor(status, run);
  const pipelineFailure = pipelineFailureFor(status, run, product);
  const memorySafety = status.memory_safety || run.memory_safety || {};
  const preflightStopped = rasterPreflightStopped(productStatus, pipelineFailure, product);
  const diagnosticIssue = diagnosticIssueFor(productStatus, pipelineFailure, status, run, product);
  const banner = $("productBanner");
  const descriptions = {
    accepted: ["Validated map", "Accepted", "Orthomosaic and DSM passed product, georeference, and QA checks."],
    accepted_with_override: ["Qualified operator delivery", "Delivered with exception", "An operator chose to deliver this candidate with a measured QA exception. It is not equivalent to a fully validated map."],
    rejected: ["QA rejection", "Candidate rejected", "The candidate is retained as evidence but is not published as a map product."],
    unreferenced: ["Reference contract not met", "Unreferenced candidate", "Raster geometry exists, but no UTM-georeferenced deliverable is published."],
    invalid: ["Structural product failure", "Invalid candidate", "A required orthomosaic or DSM is missing, corrupt, incompatible, or spatially inconsistent."],
    action_required: ["Operator action", "Build needs an adjustment", (pipelineFailure && (pipelineFailure.summary || pipelineFailure.message)) || "Review the measured constraint and choose how the next attempt should run."],
    failed: ["Build stopped before product validation", "Build failed", userFacingRunMessage(status.message || run.message) || (hasSavedSurface ? "The dense surface is saved; resume the raster stages or rebuild from photos." : "Review the preserved engine evidence, then rebuild from photos.")],
    memory_safety_stopped: ["System protected", "Build stopped safely", memorySafety.message || "DroneStrata stopped the active stage before system memory was exhausted. Your photos and run evidence are intact. Free memory and Retry, or change the engine or settings in Expert controls; DroneStrata will not choose for you."],
    interrupted: [hasSavedSurface ? "Resume available" : "Rebuild available", "Build interrupted", hasSavedSurface ? "The server stopped after the dense surface was saved. Resume verifies it before continuing." : "The server stopped before a reusable surface was saved. Logs and run evidence remain preserved."],
    stopped: ["Evidence retained", "Build stopped", hasSavedSurface ? "No candidate was published. The verified dense surface remains ready to resume." : "No candidate was published. Rebuilding starts from photos and keeps this run intact."]
  };
  descriptions.preflight_stopped = ["Raster preflight stopped", "Map not rendered", hasSavedSurface ? "A measured raster check stopped before a complete map candidate existed. The saved surface remains available, and no orthomosaic was published." : "A measured raster check stopped before a complete map candidate existed. No orthomosaic was published."];
  const normalized = preflightStopped ? "preflight_stopped" : descriptions[productStatus] ? productStatus : descriptions[String(status.status || "").toLowerCase()] ? String(status.status).toLowerCase() : "failed";
  const [kicker, title, message] = descriptions[normalized];
  banner.className = `productBanner ${productTone(normalized)}`;
  banner.querySelector("use").setAttribute("href", `#i-${normalized === "accepted" || normalized === "accepted_with_override" ? "check" : normalized === "interrupted" || normalized === "stopped" || normalized === "memory_safety_stopped" ? "history" : "alert"}`);
  $("productKicker").textContent = kicker;
  $("resultsTitle").textContent = title;
  $("productMessage").textContent = (!product.accuracy_plan_id && ["accepted","accepted_with_override"].includes(normalized))
    ? `${message} Independent delivered-map accuracy is untested.` : message;
  const badgeStatus = productStatus !== "not_published" ? productStatus : normalized;
  setBadge($("productStateBadge"), humanize(badgeStatus), productTone(badgeStatus));
  renderPipelineFailure(status, run, product);
  renderDiagnostician(status, run, diagnosticIssue);
  renderQa(product, run, status);
  renderArtifacts(run, status, product);
  renderEvidenceMap(product, run, status);
  const productRunId = run.run_id || status.job_id || "";
  showAccuracyReview(productRunId, product);
  const resumable = ["action_required", "rejected", "unreferenced", "invalid", "failed", "interrupted", "stopped", "memory_safety_stopped"].includes(normalized)
    && retryAllowedFor(status, run, product);
  const checkpointResume = resumable && resumeAvailableFor(status, run);
  const failureOwnsRecoveryActions = Boolean(pipelineFailure);
  $("retryButton").hidden = !resumable || failureOwnsRecoveryActions;
  $("retryButton").disabled = isBuildRunning() || !productRunId;
  $("retryButton").title = isBuildRunning() ? "Stop the active build before rebuilding" : "Start from the source photos and preserve this run";
  $("retryButton").dataset.runId = productRunId;
  $("retryButton").querySelector("span").textContent = checkpointResume ? "Rebuild from photos" : "Retry build";
  $("resumeButton").hidden = !checkpointResume || failureOwnsRecoveryActions;
  $("resumeButton").disabled = isBuildRunning() || !productRunId;
  $("resumeButton").title = isBuildRunning() ? "Stop the active build before resuming" : String(resumeSupport.reason || "Verify and reuse the saved camera solution and dense surface, then rerun DSM, orthomosaic, and QA");
  $("resumeButton").dataset.runId = productRunId;
  $("resumeButton").querySelector("span").textContent = String(resumeSupport.label || "Resume raster stages");
  renderBaselineButton(productRunId, ["accepted", "accepted_with_override"].includes(productStatus));
  $("exportPackageButton").querySelector("span").textContent = ["accepted", "accepted_with_override"].includes(productStatus) ? "Export Package" : "Export debug package";
  if (productRunId && !state.baselineByRun.has(productRunId)) refreshBaselineStatus(productRunId).catch(() => {});
}

function qaFailureRecoveryDescription(failure, { overridden, canOverride, hasRetainedCandidate }) {
  if (overridden) return "Accepted by an explicit operator decision.";
  let description = canOverride
    ? hasRetainedCandidate
      ? "A complete candidate exists in quarantine. Promotion publishes it only after this measured exception is acknowledged."
      : "No complete map candidate exists. An explicit exception applies to a new full rebuild; it does not publish this stopped run."
    : "Structural product requirement. This cannot be relabeled as accepted.";
  const targetedInfill = targetedInfillPlanFor(failure, failure && (failure.evidence || failure.context));
  if (targetedInfill) {
    const estimate = targetedInfillEstimateText(targetedInfill);
    description += ` Targeted infill is available only after software recovery is exhausted${estimate ? `: ${estimate}` : ""}.`;
  }
  return description;
}

function renderQa(product, run, status) {
  const qa = product.qa || run.qa || {};
  const metrics = qa.metrics || {};
  const ortho = ((product.artifacts || {}).ortho) || {};
  const crs = ortho.crs || {};
  const transform = Array.isArray(ortho.geo_transform) ? ortho.geo_transform.map(Number) : [];
  const pixelX = transform.length >= 6 ? Math.hypot(transform[1], transform[2]) : Number.NaN;
  const pixelY = transform.length >= 6 ? Math.hypot(transform[4], transform[5]) : Number.NaN;
  const referenceStatus = String(ortho.georeference_status || "");
  const productFacts = [];
  if (crs.epsg !== undefined && crs.epsg !== null) productFacts.push(metricCard("Coordinate system", `EPSG:${crs.epsg}`, crs.is_utm ? "ok" : "bad"));
  else if (referenceStatus) productFacts.push(metricCard("Map reference", humanize(referenceStatus), referenceStatus === "utm" ? "ok" : "bad"));
  if (Number.isFinite(pixelX) && Number.isFinite(pixelY) && pixelX > 0 && pixelY > 0) {
    const equal = Math.abs(pixelX - pixelY) <= Math.max(pixelX, pixelY) * .01;
    const formatResolution = (value) => `${value < .1 ? value.toFixed(3) : value.toFixed(2)} m`;
    productFacts.push(metricCard("Ground pixel", equal ? formatResolution((pixelX + pixelY) / 2) : `${formatResolution(pixelX)} x ${formatResolution(pixelY)}`));
  }
  if (Number(ortho.width) > 0 && Number(ortho.height) > 0) {
    productFacts.push(metricCard("Map dimensions", `${Number(ortho.width).toLocaleString()} x ${Number(ortho.height).toLocaleString()} px`));
  }
  const productDigest = String(ortho.content_sha256 || "");
  if (product.run_id && /^[0-9a-f]{64}$/.test(productDigest)) {
    productFacts.push(metricCard("Product identity", `${String(product.run_id).slice(-12)} / ${productDigest.slice(0, 12)}`, "info"));
  }
  const georeference = metrics.georeference && typeof metrics.georeference === "object" ? metrics.georeference : {};
  const residuals = georeference.residuals && typeof georeference.residuals === "object" ? georeference.residuals : {};
  const expectedHorizontal = Number(georeference.expected_horizontal_accuracy_m ?? residuals.expected_horizontal_accuracy_m);
  const horizontalRmse = Number(residuals.horizontal_rmse_m);
  const referenceMode = String(((run.configuration || {}).georef_mode) || "exif");
  if (Number.isFinite(expectedHorizontal) && expectedHorizontal > 0) {
    productFacts.push(metricCard(
      "Expected absolute accuracy",
      `About ${expectedHorizontal.toFixed(1)} m`,
      referenceMode === "gcp" ? "info" : "warn"
    ));
  }
  if (Number.isFinite(horizontalRmse)) {
    productFacts.push(metricCard(
      "Camera reference fit",
      `${horizontalRmse.toFixed(2)} m RMSE`,
      Number.isFinite(expectedHorizontal) && horizontalRmse <= expectedHorizontal ? "ok" : "warn"
    ));
  }
  const independent = georeference.basemap_verification && typeof georeference.basemap_verification === "object" ? georeference.basemap_verification : {};
  if (independent.status) {
    const independentlyPassed = independent.status === "passed";
    productFacts.push(metricCard(
      "Independent checkpoint",
      independentlyPassed ? "Passed" : "Not supplied",
      independentlyPassed ? "ok" : "warn"
    ));
  }
  const confidenceEvidence = metrics.relative_confidence && typeof metrics.relative_confidence === "object" ? metrics.relative_confidence : {};
  const confidenceMedian = Number(confidenceEvidence.median);
  const lowConfidenceFraction = Number(confidenceEvidence.low_confidence_fraction);
  if (confidenceEvidence.status === "generated" && Number.isFinite(confidenceMedian)) {
    productFacts.push(metricCard("Relative confidence", `${Math.round(confidenceMedian)} / 100 median`, confidenceMedian >= 70 ? "ok" : confidenceMedian >= 50 ? "warn" : "bad"));
  }
  if (confidenceEvidence.status === "generated" && Number.isFinite(lowConfidenceFraction)) {
    productFacts.push(metricCard("Low-confidence area", `${(lowConfidenceFraction * 100).toFixed(1)}%`, lowConfidenceFraction <= .05 ? "ok" : lowConfidenceFraction <= .2 ? "warn" : "bad"));
  }
  const orderedKeys = Object.keys(qaLabels).filter((key) => metrics[key] !== undefined);
  const qaMarkup = orderedKeys.map((key) => {
    return metricCard(qaLabels[key], formatMetric(key, metrics[key]), qaMetricTone(key, Number(metrics[key])));
  }).join("");
  $("qaMetrics").innerHTML = productFacts.join("") + (qaMarkup || metricCard("QA evidence", qa.status ? humanize(qa.status) : "No complete metric set", qa.status === "passed" ? "ok" : "warn"));
  $("qaState").textContent = qa.status ? humanize(qa.status) : "Contract incomplete";

  const failures = mergeFailures(qa.failures || [], status.qa_failures || [], run.qa_failures || [], run.overrideable_failures || status.overrideable_failures || [])
    .filter((failure) => !isResourceFailure(failure));
  const contractIssues = (product.contract_issues || []).map((issue) => ({ ...issue, overrideable: false }));
  const allFailures = failures.concat(contractIssues);
  const evidenceWarnings = (Array.isArray(qa.warnings) ? qa.warnings : [])
    .map((warning, index) => typeof warning === "string" ? { code: `qa.warning.${index + 1}`, message: warning } : warning)
    .filter((warning) => warning && typeof warning === "object");
  const candidateArtifacts = product && product.artifacts || {};
  const hasRetainedCandidate = Boolean(
    product && product.state === "rejected"
    && candidateArtifacts.ortho && candidateArtifacts.ortho.path
    && candidateArtifacts.dsm && candidateArtifacts.dsm.path
  );
  const container = $("qaFailures");
  container.hidden = allFailures.length === 0 && evidenceWarnings.length === 0;
  const warningMarkup = evidenceWarnings.map((warning) => `<div class="failureItem evidenceWarning">${icon("info")}<div><strong>${escapeHtml(warning.message || warning.detail || humanize(warning.code || "Evidence limitation"))}</strong><span>Nonblocking evidence limitation. No operator override is required.</span></div></div>`).join("");
  const failureMarkup = allFailures.map((failure) => {
    const overridden = Boolean(failure.overridden);
    const canOverride = Boolean(failure.overrideable) && !overridden;
    const mode = hasRetainedCandidate ? "promote" : "retry";
    const retryBlocked = mode === "retry" && isBuildRunning();
    const recoveryDescription = qaFailureRecoveryDescription(failure, { overridden, canOverride, hasRetainedCandidate });
    return `<div class="failureItem ${canOverride ? "" : "structural"}">${icon(overridden ? "check" : "alert")}<div><strong>${escapeHtml(failure.message || humanize(failure.code || "quality exception"))}</strong><span>${escapeHtml(recoveryDescription)}</span></div>${canOverride ? `<button class="secondaryButton qaOverrideButton" type="button" data-code="${escapeHtml(failure.code)}" data-mode="${mode}"${retryBlocked ? ' disabled title="Stop the active build before starting a rebuild"' : ""}>${hasRetainedCandidate ? "Review candidate promotion" : "Rebuild with exception"}</button>` : ""}</div>`;
  }).join("");
  container.innerHTML = warningMarkup + failureMarkup;
  $$(".qaOverrideButton", container).forEach((button) => button.addEventListener("click", () => openQaOverride(button.dataset.code, allFailures.find((failure) => String(failure.code) === button.dataset.code), button.dataset.mode)));
}

function mergeFailures(...collections) {
  const merged = new Map();
  collections.flat().forEach((failure, index) => {
    const item = typeof failure === "string" ? { code: `qa.failure.${index + 1}`, message: failure, overrideable: true } : { ...failure };
    const code = String(item.code || `qa.failure.${index + 1}`);
    merged.set(code, { ...(merged.get(code) || {}), ...item, code });
  });
  return Array.from(merged.values());
}

const EVIDENCE_MAP_CLASS_LABELS = {
  supported: "Independently supported",
  qualified: "Usable, qualified (bounded fill)",
  software_path: "Software recovery or qualification path",
  needs_new_photos: "New photos required (targeted infill)",
};

function evidenceMapArtifactUrl(run, status, name) {
  const durableRecords = Array.isArray(run.artifacts) ? run.artifacts : [];
  const capabilityRecords = Array.isArray(status.artifact_capabilities) ? status.artifact_capabilities : [];
  const record = [...capabilityRecords, ...durableRecords].find(
    (item) => item && item.artifact_id && String(item.name || "") === name
  );
  if (!record) return "";
  return String(record.url || `/api/map/artifact?id=${record.artifact_id}`);
}

function renderEvidenceMap(product, run, status) {
  const section = $("evidenceMapSection");
  const metrics = ((product.qa || {}).metrics) || {};
  const evidence = metrics.evidence_map;
  const imageUrl = evidenceMapArtifactUrl(run, status, "evidence_map_v0.png");
  const rendered = evidence && evidence.status === "rendered" && imageUrl;
  section.hidden = !rendered;
  if (!rendered) return;
  const image = $("evidenceMapImage");
  if (image.dataset.src !== imageUrl) {
    image.src = imageUrl;
    image.dataset.src = imageUrl;
  }
  const fractions = evidence.class_fractions_of_expected || {};
  const legendSpecs = evidence.legend || {};
  const legend = $("evidenceMapLegend");
  legend.replaceChildren(
    ...Object.entries(EVIDENCE_MAP_CLASS_LABELS).map(([key, label]) => {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "evidenceMapSwatch";
      const color = (legendSpecs[key] || {}).color_rgba || [128, 128, 128, 170];
      swatch.style.background = `rgba(${color[0]}, ${color[1]}, ${color[2]}, ${(color[3] || 255) / 255})`;
      const text = document.createElement("span");
      text.textContent = `${label} — ${formatEvidencePercent(fractions[key] || 0)}`;
      item.append(swatch, text);
      return item;
    })
  );
  const deficit = (fractions.software_path || 0) + (fractions.needs_new_photos || 0);
  $("evidenceMapSummary").textContent =
    `${formatEvidencePercent(fractions.supported || 0)} supported · ` +
    `${formatEvidencePercent(fractions.qualified || 0)} qualified · ` +
    `${formatEvidencePercent(deficit)} missing evidence`;
  wireEvidenceMapActions(run, status);
}

function wireEvidenceMapActions(run, status) {
  const runId = run.run_id || status.job_id || "";
  const feedback = $("evidenceDispositionStatus");
  const reportButton = $("complianceReportButton");
  reportButton.disabled = !runId;
  reportButton.onclick = async () => {
    feedback.textContent = "Generating hash-bound report…";
    try {
      const result = await api("/api/map/report", { run_id: runId });
      const url = result && result.report && result.report.url;
      feedback.textContent = url ? "Report ready." : "Report generated but not registered.";
      if (url) window.open(url, "_blank", "noopener");
    } catch (error) {
      feedback.textContent = `Report failed: ${error && error.message ? error.message : error}`;
    }
  };
  const send = async (disposition, note) => {
    feedback.textContent = "Recording…";
    try {
      await api("/api/map/evidence-disposition", {
        run_id: runId, disposition, classification: "evidence_map_v0", note: note || "",
      });
      feedback.textContent = disposition === "agree"
        ? "Recorded: evidence agreed."
        : "Recorded: dispute logged for calibration.";
    } catch (error) {
      feedback.textContent = `Not recorded: ${error && error.message ? error.message : error}`;
    }
  };
  $("evidenceAgreeButton").onclick = () => send("agree");
  $("evidenceDisputeButton").onclick = () => {
    const note = window.prompt("Describe what looks wrong (region, class, why):", "");
    if (note !== null) send("dispute", note);
  };
}

function renderArtifacts(run, status, product) {
  const durableRecords = Array.isArray(run.artifacts) ? run.artifacts : [];
  const capabilityRecords = Array.isArray(status.artifact_capabilities) ? status.artifact_capabilities : [];
  const recordsById = new Map();
  [...durableRecords, ...capabilityRecords].forEach((record) => {
    if (record && record.artifact_id) recordsById.set(record.artifact_id, { ...(recordsById.get(record.artifact_id) || {}), ...record });
  });
  const records = Array.from(recordsById.values());
  const productPaths = new Map();
  Object.entries(product.artifacts || {}).forEach(([kind, artifact]) => {
    if (artifact && artifact.path) productPaths.set(String(artifact.path), { kind, artifact });
  });
  const bundleArtifacts = product.bundle && typeof product.bundle === "object" && product.bundle.artifacts && typeof product.bundle.artifacts === "object"
    ? product.bundle.artifacts
    : {};
  const previewRenderContract = product.bundle && typeof product.bundle.preview_render_contract === "object"
    ? product.bundle.preview_render_contract
    : {};
  Object.entries(bundleArtifacts).forEach(([role, artifact]) => {
    if (artifact && artifact.path) productPaths.set(String(artifact.path), { kind: role, artifact });
  });
  const priority = { ortho: 0, dsm: 1, confidence: 2, preview: 3, contract: 4, report: 5, evidence: 6 };
  const productStatus = effectiveProductStatus(status);
  const publishable = ["accepted", "accepted_with_override"].includes(productStatus);
  const artifacts = records.map((record) => {
    const lower = String(record.name || "").toLowerCase();
    const declared = productPaths.get(String(record.path || ""));
    let kind = (declared && declared.kind) || "evidence";
    if (declared) {
      if (kind === "quality_report") kind = "report";
      else if (!["ortho", "dsm", "confidence", "preview"].includes(kind)) kind = "evidence";
    } else if (/preview\.(png|jpg|jpeg)$/.test(lower)) kind = "preview";
    else if (lower.includes("product_contract")) kind = "contract";
    else if (lower.endsWith(".tif") && lower.includes("ortho")) kind = "ortho";
    else if (lower.endsWith(".tif") && (lower.includes("dsm") || lower.includes("z_num"))) kind = "dsm";
    else if (lower === "confidence.tif") kind = "confidence";
    else if ([".json", ".html", ".md", ".pdf"].some((suffix) => lower.endsWith(suffix))) kind = "report";
    const expectedDigest = String((declared && declared.artifact && declared.artifact.content_sha256) || "");
    const previewRenderBound = kind !== "preview" || Boolean(
      previewRenderContract.schema === "dronestrata.preview-render-contract/v1"
      && previewRenderContract.preview_content_sha256 === expectedDigest
      && previewRenderContract.source_orthomosaic_sha256 === String(((product.artifacts || {}).ortho || {}).content_sha256 || "")
      && /^[0-9a-f]{64}$/.test(String(previewRenderContract.rgba_pixel_sha256 || ""))
    );
    const bound = Boolean(
      declared
      && /^[0-9a-f]{64}$/.test(expectedDigest)
      && expectedDigest === String(record.content_sha256 || "")
      && String(record.run_id || run.run_id || "") === String(product.run_id || run.run_id || "")
      && previewRenderBound
    );
    return { ...record, kind, bound, expectedDigest };
  }).filter((artifact) => !publishable || artifact.bound || artifact.kind === "contract")
    .sort((a, b) => (priority[a.kind] ?? 9) - (priority[b.kind] ?? 9));
  $("artifactTitle").textContent = publishable ? "Delivery files" : "Debug evidence";
  $("artifactSummary").textContent = `${artifacts.length} registered file${artifacts.length === 1 ? "" : "s"}`;
  $("artifactList").innerHTML = artifacts.slice(0, 18).map((artifact) => {
    const deliveryLabel = { ortho: "Orthomosaic", dsm: "DSM", confidence: "Confidence map", preview: "Map preview", contract: "Product contract", report: "QA report", evidence: artifact.name }[artifact.kind];
    const debugLabel = { ortho: "Unpublished orthomosaic candidate", dsm: "Unpublished DSM candidate", confidence: "Candidate confidence evidence", preview: "Candidate preview evidence", contract: "Candidate contract", report: "QA evidence", evidence: artifact.name }[artifact.kind];
    const label = publishable ? deliveryLabel : debugLabel;
    const artifactDetail = artifact.kind === "confidence"
      ? `Relative reconstruction evidence, not absolute accuracy - ${formatBytes(artifact.size_bytes)}`
      : `${artifact.name || "Registered artifact"} - ${formatBytes(artifact.size_bytes)}`;
    return `<a class="artifactLink${publishable ? "" : " debugArtifact"}" href="/api/map/artifact?id=${encodeURIComponent(artifact.artifact_id)}" ${artifact.kind === "preview" ? 'target="_blank" rel="noopener"' : `download="${escapeHtml(artifact.name || "dronestrata-artifact")}"`}>${icon(artifact.kind === "preview" ? "image" : ["ortho", "dsm", "confidence"].includes(artifact.kind) ? "map" : "package")}<span><strong>${escapeHtml(label || artifact.name || "Run evidence")}</strong><span>${escapeHtml(artifactDetail)}</span></span>${icon("download")}</a>`;
  }).join("") || `<div class="inlineNotice">Registered artifact links appear after the run manifest is persisted.</div>`;
  const preview = artifacts.find((artifact) => artifact.kind === "preview" && artifact.bound);
  const previewContainer = $("mapPreview");
  const previewDigest = String((preview || {}).content_sha256 || "");
  if (preview && publishable && !state.previewIntegrityFailures.has(previewDigest)) {
    const sourceUrl = `/api/map/artifact?id=${encodeURIComponent(preview.artifact_id)}`;
    previewContainer.innerHTML = `<div class="previewPlaceholder">${icon("history")}<strong>Verifying map preview</strong><span>Checking this image against the accepted run.</span></div><img hidden data-run-id="${escapeHtml(product.run_id || run.run_id || "")}" data-content-sha256="${escapeHtml(previewDigest)}" alt="Orthomosaic preview from validated run ${escapeHtml(product.run_id || run.run_id || "")}" />`;
    showVerifiedPreview(
      previewContainer,
      previewContainer.querySelector("img"),
      sourceUrl,
      previewDigest,
      previewRenderContract
    );
  } else {
    const integrityFailed = publishable && state.previewIntegrityFailures.has(previewDigest) && previewDigest;
    previewContainer.innerHTML = `<div class="previewPlaceholder">${icon(integrityFailed ? "alert" : "map")}<strong>${integrityFailed ? "Preview integrity failed" : publishable ? "Preview identity unavailable" : "No published map"}</strong><span>${integrityFailed ? "The accepted GeoTIFF remains available; the inconsistent preview was withheld." : publishable ? "The orthomosaic remains downloadable, but no preview with the same validated run and hash was published." : "Candidate rasters remain labeled as debug evidence until accepted."}</span></div>`;
  }
}

async function refreshMapStatus() {
  if (state.busy.has("status")) return;
  state.busy.add("status");
  const requestStartedAt = Date.now();
  let statusReceived = false;
  try {
    const status = await api("/api/map/status", undefined, { timeoutMs: 8000 });
    statusReceived = true;
    recordMapTransport(true);
    const previousTerminal = state.map && !state.map.running && effectiveProductStatus(state.map);
    const previousStatus = String((state.map || {}).status || "").toLowerCase();
    if (!adoptMapSnapshot(status)) return;
    state.pollSequence += 1;
    renderMapStatus(status);
    if (status.running || state.pollSequence % 3 === 0 || status.product_status !== "not_published") {
      await refreshDurableState(8000).catch(() => {});
    }
    const nowTerminal = !status.running && effectiveProductStatus(status);
    if (previousStatus !== "memory_safety_stopped" && String(status.status || "").toLowerCase() === "memory_safety_stopped") {
      toast("Build stopped safely", (status.memory_safety || {}).message || status.message, "warning", 0);
    }
    if (previousStatus !== "action_required" && String(status.status || "").toLowerCase() === "action_required") {
      const failure = status.failure || {};
      toast("Build needs an adjustment", failure.summary || failure.message || status.message, "warning", 0);
    }
    if (previousTerminal !== nowTerminal && ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(nowTerminal)) {
      toast(nowTerminal === "accepted" ? "Map accepted" : "Map build finished", productStateMessage(nowTerminal), nowTerminal === "accepted" ? "success" : "warning", 8000);
    }
    setConnection("online", "Local session");
  } catch (error) {
    // A fresh SSE snapshot still proves the service is reachable even when one
    // fallback poll fails. Never replace that newer evidence with a stale error.
    if (!statusReceived && state.lastMapResponseAt <= requestStartedAt) {
      recordMapTransport(false);
      setConnection("offline", "Connection lost");
      renderEngineActivity(state.liveMap || state.map || {});
    }
  } finally {
    state.busy.delete("status");
    scheduleMapPoll(isBuildRunning() ? 1400 : 12000);
  }
}

function productStateMessage(productStatus) {
  return {
    accepted: "Orthomosaic, DSM, UTM reference, and QA checks passed.",
    accepted_with_override: "The candidate was delivered by operator decision with a recorded QA exception; it is not a fully validated map.",
    rejected: "The candidate did not pass QA and was not published.",
    unreferenced: "No UTM map product was published.",
    invalid: "A structural product check failed."
  }[productStatus] || "Run evidence is ready.";
}

function scheduleMapPoll(delay) {
  window.clearTimeout(state.pollTimer);
  state.pollTimer = window.setTimeout(refreshMapStatus, delay);
}

async function refreshDurableState(timeoutMs = 0) {
  const options = timeoutMs ? { timeoutMs } : {};
  const [projectResponse, runsResponse] = await Promise.all([
    api("/api/projects/current", undefined, options),
    api("/api/runs/history", undefined, options)
  ]);
  hydrateProject(projectResponse.project);
  state.runs = runsResponse.runs || [];
  renderProject();
  renderDataset();
  renderRunHistory();
  renderBuildAvailability();
}

function startEventStream() {
  if (!("EventSource" in window)) return;
  if (state.eventSource) state.eventSource.close();
  const source = new EventSource("/api/events");
  state.eventSource = source;
  source.addEventListener("snapshot", (event) => {
    try {
      const snapshot = JSON.parse(event.data);
      if (snapshot.project) {
        hydrateProject(snapshot.project);
        renderDataset();
      }
      if (snapshot.map) {
        recordMapTransport(true);
        if (adoptMapSnapshot(snapshot.map)) renderMapStatus(snapshot.map);
      }
      if (snapshot.dependencies) {
        hydrateDependencies(snapshot.dependencies);
        renderDependencies();
      }
      renderProject();
      renderBuildAvailability();
    } catch (_) {
      // The periodic status request remains the fallback for malformed events.
    }
  });
}

async function refreshBaselineStatus(runId) {
  if (!runId || state.baselinePending.has(runId)) return;
  state.baselinePending.add(runId);
  renderBaselineButton(runId, true);
  try {
    const response = await api("/api/map/baseline", { action: "status", run_id: runId });
    state.baselineByRun.set(runId, Boolean(response.locked));
  } finally {
    state.baselinePending.delete(runId);
    const current = durableActiveRun();
    const currentRunId = (current && current.run_id) || (state.map || {}).job_id;
    if (currentRunId === runId) renderBaselineButton(runId, true);
  }
}

function renderBaselineButton(runId, eligible) {
  const button = $("baselineButton");
  button.hidden = !eligible;
  if (!eligible) return;
  const known = Boolean(runId) && state.baselineByRun.has(runId);
  const locked = known && state.baselineByRun.get(runId) === true;
  const pending = Boolean(runId) && state.baselinePending.has(runId);
  button.querySelector("span").textContent = pending || !known ? "Checking quality baseline" : locked ? "Clear quality baseline" : "Lock quality baseline";
  button.querySelector("use").setAttribute("href", locked ? "#i-trash" : "#i-lock");
  button.disabled = isBuildRunning() || !known || pending;
  button.title = isBuildRunning()
    ? "Stop the active build before changing its regression baseline"
    : pending || !known ? "Checking the baseline state for this run" : locked ? "Clear this run's regression baseline" : "Use this accepted product to gate future rebuilds";
}

async function lockBaseline() {
  if (isBuildRunning()) {
    toast("A build is already active", "Stop the current build before changing the regression baseline.", "warning", 7000);
    return;
  }
  const run = durableActiveRun();
  if (!run) return;
  if (!state.baselineByRun.has(run.run_id) || state.baselinePending.has(run.run_id)) {
    toast("Baseline status is still loading", "Wait for this run's baseline state before changing it.", "warning", 4500);
    return;
  }
  const clearing = state.baselineByRun.get(run.run_id) === true;
  const approved = await confirmAction({
    kicker: "Regression guard",
    title: clearing ? "Clear the quality baseline?" : "Lock this quality baseline?",
    detail: clearing ? "Future rebuilds will no longer be gated against this product." : "Future rebuilds of the same photo dataset are auto-rejected when coverage, sharpness, seams, alignment, or extent regress.",
    confirmLabel: clearing ? "Clear baseline" : "Lock baseline",
    danger: clearing
  });
  if (!approved) return;
  try {
    await api("/api/map/baseline", { action: clearing ? "clear" : "lock", run_id: run.run_id });
    state.baselineByRun.set(run.run_id, !clearing);
    renderBaselineButton(run.run_id, true);
    toast(clearing ? "Quality baseline cleared" : "Quality baseline locked", clearing ? "Future builds are no longer gated against this product." : "Future rebuilds are gated against this accepted product.", clearing ? "warning" : "success");
  } catch (error) {
    toast(clearing ? "Baseline not cleared" : "Baseline not locked", error.message, "error", 0);
  }
}

function openQaOverride(code, failure, mode = "publish") {
  $("qaOverrideForm").dataset.mode = mode;
  $("qaOverrideCode").value = code || "";
  const failureMessage = failure && failure.message ? failure.message : humanize(code);
  $("qaOverrideMessage").textContent = mode === "retry"
    ? `${failureMessage} This does not publish the stopped run. It starts the longest recovery path: alignment, georeferencing, dense reconstruction, DSM, orthomosaic, and QA all run again from the source photos.`
    : failureMessage;
  $("qaOverrideTitle").textContent = mode === "retry" ? "Rebuild with QA exception" : "Promote retained candidate";
  $("qaOverrideSubmit").textContent = mode === "retry" ? "Record exception and rebuild" : "Promote with exception";
  $("qaOverrideReason").value = "";
  $("qaOverrideAck").value = "";
  $("qaOverrideDialog").showModal();
  $("qaOverrideReason").focus();
}

async function submitQaOverride(event) {
  event.preventDefault();
  const run = durableActiveRun();
  if (!run) return;
  const reason = $("qaOverrideReason").value.trim();
  const acknowledgement = $("qaOverrideAck").value.trim();
  if (!reason || acknowledgement.length < 8) {
    toast("Acknowledgement required", "Record a reason and an explicit acknowledgement.", "warning");
    return;
  }
  if ($("qaOverrideForm").dataset.mode === "retry") {
    const qaOverrides = { ...((state.overrides && state.overrides.qa_overrides) || {}), [$("qaOverrideCode").value]: true };
    state.overrides = { ...state.overrides, qa_overrides: qaOverrides };
    state.acknowledgements.push({
      code: "qa_override_retry",
      confirmed: true,
      decision: "accepted-risk",
      reason,
      acknowledgement,
      qa_code: $("qaOverrideCode").value,
      recorded_at: new Date().toISOString()
    });
    $("qaOverrideDialog").close();
    await retryRun(run.run_id);
    return;
  }
  try {
    const response = await api("/api/map/accept-override", {
      run_id: run.run_id,
      code: $("qaOverrideCode").value,
      reason,
      acknowledgement
    });
    $("qaOverrideDialog").close();
    await refreshDurableState();
    if (response.manager && response.manager.status) {
      state.map = response.manager.status;
    } else if (response.run) {
      state.map = {
        ...(state.map || {}),
        job_id: response.run.run_id,
        running: false,
        status: response.run.status,
        product_status: response.run.product_status,
        product: response.run.product,
        message: response.run.message,
        qa_failures: response.run.qa_failures || response.remaining_failures || [],
        overrideable_failures: response.run.overrideable_failures || []
      };
    } else {
      state.map = await api("/api/map/status");
    }
    renderMapStatus(state.map || {});
    const remaining = response.remaining_failures || [];
    if (response.published) {
      toast("Product accepted with override", "The auditable operator decision is attached to the published delivery.", "success", 7000);
    } else {
      toast("QA exception recorded", `${remaining.length} unresolved QA failure${remaining.length === 1 ? " remains" : "s remain"}; the candidate is still rejected.`, "warning", 8000);
    }
  } catch (error) {
    toast("Override not accepted", error.message, "error", 0);
  }
}

function openExportDialog() {
  const status = effectiveProductStatus(state.map || {});
  $("includeRejectedWrap").hidden = ["accepted", "accepted_with_override"].includes(status);
  $("includeRejectedDebug").checked = false;
  $("exportDialog").showModal();
  $("operatorNotes").focus();
}

async function exportPackage(event) {
  event.preventDefault();
  const run = durableActiveRun();
  if (!run) return;
  const productStatus = effectiveProductStatus(state.map || {});
  if (!["accepted", "accepted_with_override"].includes(productStatus) && !$("includeRejectedDebug").checked) {
    toast("Explicit debug export approval required", "Confirm that this package contains rejected evidence and no accepted map product.", "warning");
    $("includeRejectedDebug").focus();
    return;
  }
  try {
    $("exportSubmit").disabled = true;
    const result = await api("/api/package/export", {
      run_id: run.run_id,
      operator_notes: $("operatorNotes").value.trim(),
      require_measured_accuracy: $("requireMeasured").checked,
      include_rejected_debug: $("includeRejectedDebug").checked
    }, { responseType: "blob", filename: "dronestrata-delivery.zip" });
    downloadBlob(result);
    $("exportDialog").close();
    toast("Delivery package ready", result.filename, "success");
  } catch (error) {
    toast("Package export failed", error.message, "error", 0);
  } finally {
    $("exportSubmit").disabled = false;
  }
}

function humanize(value) {
  return String(value || "").replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function switchView(view) {
  if (!$( `${view}View` )) return;
  state.activeView = view;
  $$(".workspaceView").forEach((element) => {
    const active = element.dataset.view === view;
    element.hidden = !active;
    element.classList.toggle("active", active);
  });
  $$(".navButton").forEach((button) => {
    const active = button.dataset.viewTarget === view;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("mainContent").scrollTo({ top: 0, behavior: "smooth" });
  if (view === "mission") refreshMission().catch(() => {});
  if (view === "runs") refreshRuns().catch(() => {});
}

async function refreshMission() {
  try {
    state.mission = await api("/api/project/mission");
    renderMission();
  } catch (error) {
    toast("Mission status unavailable", error.message, "error");
  }
}

function renderMission() {
  const response = state.mission || {};
  const reference = response.mission || (state.project && state.project.mission) || null;
  const stored = response.stored || {};
  const summary = (reference && reference.mission_summary) || stored.mission_summary || {};
  const validation = (reference && reference.validation) || stored.validation || {};
  const validationOk = reference && Object.prototype.hasOwnProperty.call(reference, "validation_ok") ? reference.validation_ok : Object.prototype.hasOwnProperty.call(stored, "validation_ok") ? stored.validation_ok : validation.ok;
  const payloadPresent = Boolean(reference && reference.payload_id && stored.ok === true && stored.payload);
  const available = payloadPresent && validationOk !== false;
  const nextMissionIdentity = available ? `${reference.payload_id}:${reference.sha256 || stored.sha256 || ""}` : "";
  if (state.djiMissionIdentity && state.djiMissionIdentity !== nextMissionIdentity) invalidateDjiPreview();
  state.djiMissionIdentity = nextMissionIdentity;
  setBadge($("missionStatus"), available ? "Validated" : payloadPresent || reference ? "Needs review" : "No mission", available ? "ok" : payloadPresent || reference ? "bad" : "neutral");
  $("downloadMissionButton").hidden = !available;
  if (!payloadPresent) {
    $("missionSummary").innerHTML = "";
  } else {
    const payloadMission = ((stored.payload || {}).mission) || {};
    const settings = payloadMission.settings || {};
    const waypointCount = summary.waypoint_count || summary.photo_waypoints || (payloadMission.waypoints || []).length || "-";
    $("missionSummary").innerHTML = `<div class="missionFacts">${[
      ["Mission", summary.name || settings.name || reference.payload_id],
      ["Waypoints", waypointCount],
      ["Height", summary.altitude_m || settings.altitude_m ? `${summary.altitude_m || settings.altitude_m} m` : "Mixed"],
      ["Identity", String(reference.sha256 || stored.sha256 || "").slice(0, 12) || "Verified"],
      ["Validation", validationOk === false ? "Needs review" : "Passed"]
    ].map(([label, value]) => `<div class="missionFact"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join("")}</div>`;
  }
  const dataset = state.project && state.project.dataset;
  $("captureDataset").textContent = dataset ? `${dataset.image_count || ""} photos from ${shortPath(dataset.path)}` : "Choose photos in Map first";
  $("captureMissionLink").textContent = available ? "Coverage will match the exact active mission." : "No mission is required for standalone coverage.";
  $("captureMissionChoice").hidden = !available;
  $("compareActiveMission").disabled = !available;
  renderDjiAvailability();
}

function activeMissionReference() {
  return (state.mission && state.mission.mission) || (state.project && state.project.mission) || null;
}

function activeMissionIsValid() {
  const reference = activeMissionReference();
  const stored = state.mission && state.mission.stored || {};
  const validation = reference && reference.validation || stored.validation || {};
  const validationOk = reference && Object.prototype.hasOwnProperty.call(reference, "validation_ok") ? reference.validation_ok : Object.prototype.hasOwnProperty.call(stored, "validation_ok") ? stored.validation_ok : validation.ok;
  return Boolean(reference && reference.payload_id && reference.sha256 && stored.ok === true && stored.payload && validationOk !== false);
}

function activeMissionIsDemo() {
  const stored = state.mission && state.mission.stored || {};
  const payload = stored.payload || {};
  const mission = payload.mission || payload;
  return String(mission.source || "").toLowerCase().includes("demo");
}

function parseCaptureMissionPayload() {
  const stored = state.mission && state.mission.stored;
  return $("compareActiveMission").checked && activeMissionIsValid() && stored && stored.payload ? stored.payload : null;
}

function renderDjiAvailability() {
  const reference = activeMissionReference();
  const exactMissionReady = Boolean(reference && activeMissionIsValid());
  const folderReady = Boolean($("waypointRoot").value.trim());
  const previewReady = djiPreviewIsCurrent();
  $("previewDjiButton").disabled = !exactMissionReady || !folderReady;
  $("previewDjiButton").textContent = state.djiPreview && !previewReady ? "Preview again" : "Preview load";
  $("applyDjiButton").disabled = !previewReady;
  if (!exactMissionReady) setBadge($("djiStatus"), "Choose mission", "neutral");
  else if (!folderReady) setBadge($("djiStatus"), "Choose folder", "neutral");
  else if (state.djiPreview && djiPreviewExpired()) setBadge($("djiStatus"), "Preview expired", "warn");
  else if (state.djiPreview && !previewReady) setBadge($("djiStatus"), "Preview changed", "warn");
  else if (previewReady) setBadge($("djiStatus"), "Preview ready", "ok");
  else setBadge($("djiStatus"), "Preview first", "info");
}

function djiPreviewExpired(preview = state.djiPreview) {
  if (!preview || !preview.expires_at) return true;
  const expiresAt = Date.parse(preview.expires_at);
  return !Number.isFinite(expiresAt) || expiresAt <= Date.now();
}

function djiPreviewIsCurrent() {
  const preview = state.djiPreview;
  const reference = activeMissionReference();
  if (!preview || !preview.plan_id || djiPreviewExpired(preview) || !reference) return false;
  return preview._waypointRoot === $("waypointRoot").value.trim()
    && preview._missionIdentity === `${reference.payload_id}:${reference.sha256 || ""}`;
}

function invalidateDjiPreview() {
  window.clearTimeout(state.djiPreviewTimer);
  state.djiPreviewTimer = null;
  state.djiPreview = null;
  $("applyDjiButton").disabled = true;
}

function scheduleDjiPreviewExpiry() {
  window.clearTimeout(state.djiPreviewTimer);
  const expiresAt = Date.parse((state.djiPreview || {}).expires_at || "");
  if (!Number.isFinite(expiresAt)) return;
  state.djiPreviewTimer = window.setTimeout(() => renderDjiAvailability(), Math.max(0, Math.min(2_147_000_000, expiresAt - Date.now() + 25)));
}

async function downloadMission() {
  const payload = parseCaptureMissionPayload();
  if (!payload) return;
  try {
    const result = await api("/api/flight/export?package=kmz", payload, { responseType: "blob", filename: "dronestrata-mission.kmz" });
    downloadBlob(result);
    toast("Mission package ready", result.filename, "success");
  } catch (error) {
    toast("Mission export failed", error.message, "error", 0);
  }
}

function openPlanner() {
  const dialog = $("plannerDialog");
  const frame = $("plannerFrame");
  dialog.showModal();
  if (!frame.getAttribute("src")) {
    frame.addEventListener("load", () => notifyPlannerVisibility(true), { once: true });
    frame.setAttribute("src", "/planner/");
  } else {
    notifyPlannerVisibility(true);
  }
}

function notifyPlannerVisibility(visible) {
  const target = $("plannerFrame").contentWindow;
  if (!target) return;
  target.postMessage({ type: "dronestrata:planner-visibility", visible }, window.location.origin);
}

async function analyzeCapture() {
  const photosDir = (state.project && state.project.dataset && state.project.dataset.path) || $("photosDir").value.trim();
  if (!photosDir) {
    toast("Choose photos first", "Select the captured flight photos in Map.", "warning");
    switchView("map");
    return;
  }
  const overrideEnabled = $("overrideRetakeAltitude").checked;
  const altitude = Number($("retakeAltitudeM").value);
  const reason = $("retakeAltitudeReason").value.trim();
  if (overrideEnabled && (!Number.isFinite(altitude) || !reason)) {
    toast("Retake height needs a reason", "Enter a relative flight height and the operational reason.", "warning");
    return;
  }
  try {
    $("analyzeCaptureButton").disabled = true;
    $("analyzeCaptureButton").textContent = "Checking coverage";
    const payload = {
      photos_dir: photosDir,
      mission_payload: parseCaptureMissionPayload(),
      ...(overrideEnabled ? {
        retake_altitude_m: altitude,
        retake_altitude_acknowledgement: { confirmed: true, reason, reference: "height_above_takeoff" }
      } : {})
    };
    state.capture = await api("/api/capture/analyze", payload);
    state.captureOverrideDirty = false;
    lastCaptureAnalysis = state.capture;
    renderCapture();
    toast("Capture check complete", state.capture.next_action || "Coverage evidence is ready.", state.capture.verdict === "ready_to_build" ? "success" : "warning", 7000);
  } catch (error) {
    toast("Capture check failed", error.message, "error", 0);
  } finally {
    $("analyzeCaptureButton").disabled = false;
    $("analyzeCaptureButton").textContent = "Check capture success";
  }
}

function renderCapture() {
  const result = state.capture;
  if (!result) {
    $("captureResults").hidden = true;
    setBadge($("captureStatus"), "Not checked", "neutral");
    return;
  }
  $("captureResults").hidden = false;
  const summary = result.summary || {};
  const tone = result.verdict === "ready_to_build" ? "ok" : result.verdict === "blocked" ? "bad" : "warn";
  setBadge($("captureStatus"), humanize(result.verdict), tone);
  $("captureMetrics").innerHTML = [
    metricCard("Coverage score", `${result.coverage_score ?? 0}/100`, tone),
    metricCard("GPS photos", `${summary.gps_count || 0}/${summary.photo_count || 0}`, Number(summary.gps_ratio || 0) >= .8 ? "ok" : "warn"),
    metricCard("Path gaps", String(summary.path_gap_count || 0), summary.path_gap_count ? "warn" : "ok"),
    metricCard("Retake points", String(summary.retake_waypoint_count || 0), summary.retake_waypoint_count ? "warn" : "ok")
  ].join("");
  const decision = $("captureDecision");
  decision.className = `inlineNotice ${tone === "ok" ? "success" : tone === "bad" ? "error" : "warning"}`;
  decision.textContent = result.next_action || humanize(result.verdict);
  const altitudeDecision = result.altitude_decision || {};
  $("retakeAltitude").hidden = !result.retake_payload;
  if (altitudeDecision.altitude_m && !$("overrideRetakeAltitude").checked) $("retakeAltitudeM").value = String(Math.round(altitudeDecision.altitude_m));
  $("exportRetakeButton").hidden = !result.retake_payload;
  $("exportRetakeButton").disabled = state.captureOverrideDirty;
}

function markCaptureOverrideDirty() {
  if (!state.capture || !state.capture.retake_payload) return;
  state.captureOverrideDirty = true;
  $("exportRetakeButton").disabled = true;
  $("analyzeCaptureButton").textContent = "Update retake plan";
  const decision = $("captureDecision");
  decision.className = "inlineNotice warning";
  decision.textContent = "Check coverage again to apply this retake-height decision before export.";
}

async function exportRetakeMission() {
  if (!state.capture || !state.capture.retake_payload) return;
  try {
    const result = await api("/api/capture/retake-export", { retake_payload: state.capture.retake_payload, package: "kmz" }, { responseType: "blob", filename: "dronestrata-retake.kmz" });
    downloadBlob(result);
    toast("Retake mission ready", result.filename, "success");
  } catch (error) {
    toast("Retake export failed", error.message, "error", 0);
  }
}

async function discoverWaypoint() {
  try {
    const response = await api("/api/waypoint/discover", {});
    const candidates = response.candidates || response.locations || response.roots || [];
    const best = candidates.find((c) => c && c.kind === "dji_waypoint_folder" && c.selectable !== false)
      || candidates.find((c) => c && c.selectable !== false && c.recommended);
    const path = (best && best.path) || response.path;
    if (path) {
      invalidateDjiPreview();
      $("waypointRoot").value = path;
      renderDjiAvailability();
      toast("Waypoint folder found", shortPath(path), "success");
    } else if (response.windows_available === false) {
      toast("No waypoint folder found", "Windows PowerShell is not reachable, so a connected phone cannot be scanned. Browse a mounted device or paste its server-visible path.", "warning");
    } else if (candidates.some((c) => c && (c.kind === "phone" || c.kind === "phone_storage"))) {
      toast("Phone found, but no DJI Fly waypoint folder", "Open DJI Fly once so it creates Android/data/dji.go.v5/files/waypoint, then set the phone's USB mode to File transfer.", "warning");
    } else {
      toast("No waypoint folder found", "Connect the phone in USB File transfer mode, or paste the folder path.", "warning");
    }
  } catch (error) {
    toast("Waypoint detection failed", error.message, "error");
  }
}

function exactMissionRequest() {
  const reference = activeMissionReference();
  if (!reference || !reference.payload_id) throw new Error("Export the exact flight from the planner before loading DJI Fly.");
  return { payload_id: reference.payload_id, mission_sha256: reference.sha256 };
}

async function previewDjiLoad() {
  try {
    const reference = activeMissionReference();
    const waypointRoot = $("waypointRoot").value.trim();
    const response = await api("/api/dji-fly/preview-load", {
      waypoint_root: waypointRoot,
      ...exactMissionRequest()
    });
    if (response.ok === false || !response.plan_id || response.mission_sha256 !== reference.sha256) {
      throw new Error(response.error || "The preview did not return an exact mission-bound transaction plan.");
    }
    state.djiPreview = {
      ...response,
      _waypointRoot: waypointRoot,
      _missionIdentity: `${reference.payload_id}:${reference.sha256 || ""}`,
      _selector: response.placeholder_selector || response.selector || null
    };
    scheduleDjiPreviewExpiry();
    renderDjiTransaction(state.djiPreview);
    renderDjiAvailability();
  } catch (error) {
    invalidateDjiPreview();
    setBadge($("djiStatus"), "Blocked", "bad");
    toast("Load preview failed", error.message, "error", 0);
  }
}

function renderDjiTransaction(transaction) {
  const container = $("djiTransaction");
  container.hidden = false;
  const placeholder = transaction.placeholder || {};
  const operations = transaction.operations || transaction.plan || [];
  const errors = transaction.errors || [];
  container.innerHTML = `${errors.length ? `<div class="inlineNotice error">${escapeHtml(errors.join(" "))}</div>` : ""}<div class="transactionFacts">${[
    ["Placeholder", placeholder.folder_name || placeholder.name || "Detected"],
    ["Rollback", transaction.rollback_supported === true ? transaction.backup_dir ? "Backup prepared" : "Available after apply" : "Not available for this connection"],
    ["Writes", Array.isArray(operations) ? operations.length : transaction.write_count || "Verified"],
    ["Plan expires", transaction.expires_at ? formatDate(transaction.expires_at) : "Preview again required"],
    ["Hash check", transaction.hash_verified === false ? "Blocked" : "Included"]
  ].map(([label, value]) => `<div class="transactionFact"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join("")}</div>`;
}

async function applyDjiLoad() {
  if (!djiPreviewIsCurrent()) {
    renderDjiAvailability();
    toast("Preview again before loading", "The transaction plan expired or no longer matches the active mission and waypoint folder.", "warning", 7000);
    return;
  }
  const transactionDetail = state.djiPreview.rollback_supported === true
    ? "The selected placeholder and matching root KMZ are backed up first. Written files and camera actions are hash-verified after apply."
    : "This device connection cannot create a rollback backup. Written files and camera actions are still hash-verified after apply.";
  let acknowledgements = [];
  if (activeMissionIsDemo()) {
    const reference = activeMissionReference();
    const decision = await confirmWithExactPhrase({
      kicker: "Demo coordinates",
      title: "Load fixed example coordinates?",
      detail: `This mission is marked as demo data. Verify its route on the map and explain why these exact coordinates are intentional. ${transactionDetail}`,
      confirmLabel: "Load demo mission",
      placeholder: "Why these exact coordinates are safe and intentional",
      requiredPhrase: "LOAD DEMO COORDINATES"
    });
    if (!decision) return;
    acknowledgements = [{
      code: "allow_demo_mission",
      confirmed: true,
      decision: "accepted-risk",
      mission_sha256: reference.sha256,
      reason: decision.reason,
      acknowledgement: decision.phrase,
      recorded_at: new Date().toISOString()
    }];
  } else {
    const approved = await confirmAction({
      kicker: "DJI Fly transaction",
      title: "Load the exact active mission?",
      detail: transactionDetail,
      confirmLabel: "Load mission"
    });
    if (!approved) return;
  }
  if (!djiPreviewIsCurrent()) {
    renderDjiAvailability();
    toast("Preview expired", "Preview the exact mission transaction again before loading.", "warning", 7000);
    return;
  }
  try {
    const response = await api("/api/dji-fly/load", {
      waypoint_root: $("waypointRoot").value.trim(),
      plan_id: state.djiPreview.plan_id,
      ...(state.djiPreview._selector ? { placeholder_selector: state.djiPreview._selector } : {}),
      ...(acknowledgements.length ? { acknowledgements } : {}),
      ...exactMissionRequest()
    });
    renderDjiTransaction(response);
    const rollbackAvailable = response.rollback_supported === true && Boolean(response.backup_dir);
    if (rollbackAvailable) {
      state.djiRollback = { waypointRoot: $("waypointRoot").value.trim(), backupDir: response.backup_dir };
      $("backupDir").value = response.backup_dir;
      $("backupDir").hidden = false;
      $("backupLabel").hidden = false;
      $("rollbackDjiButton").hidden = false;
      $("rollbackDjiButton").title = `Restore the mission previously loaded at ${shortPath(state.djiRollback.waypointRoot)}`;
    } else {
      state.djiRollback = null;
      $("backupDir").value = "";
      $("backupDir").hidden = true;
      $("backupLabel").hidden = true;
      $("rollbackDjiButton").hidden = true;
    }
    invalidateDjiPreview();
    setBadge($("djiStatus"), response.ok ? "Loaded and verified" : "Failed", response.ok ? "ok" : "bad");
    toast(response.ok ? "Mission loaded" : "Load failed", response.ok ? "DJI Fly files and camera actions were verified." : response.error || "Review the transaction evidence.", response.ok ? "success" : "error", 7000);
  } catch (error) {
    invalidateDjiPreview();
    setBadge($("djiStatus"), "Failed", "bad");
    toast("Mission load failed", error.message, "error", 0);
  }
}

async function rollbackDji() {
  if (!state.djiRollback) {
    $("rollbackDjiButton").hidden = true;
    toast("No rollback is available", "This connection did not produce a restorable backup.", "warning");
    return;
  }
  const approved = await confirmAction({
    kicker: "DJI Fly recovery",
    title: "Restore the backup?",
    detail: "The mission folder, root KMZ, and matching preview cache are restored from the recorded transaction backup.",
    confirmLabel: "Restore backup",
    danger: true
  });
  if (!approved) return;
  try {
    const response = await api("/api/dji-fly/rollback", { waypoint_root: state.djiRollback.waypointRoot, backup_dir: state.djiRollback.backupDir });
    setBadge($("djiStatus"), response.ok ? "Rolled back" : "Rollback blocked", response.ok ? "ok" : "bad");
    if (response.ok) {
      state.djiRollback = null;
      $("rollbackDjiButton").hidden = true;
      $("backupDir").hidden = true;
      $("backupLabel").hidden = true;
    }
    toast(response.ok ? "Backup restored" : "Rollback blocked", response.error || "DJI Fly transaction restored.", response.ok ? "success" : "error");
  } catch (error) {
    toast("Rollback failed", error.message, "error", 0);
  }
}

function renderRunHistory() {
  const runs = state.runs || [];
  const interrupted = runs.filter((run) => run.status === "interrupted");
  const resumableInterrupted = interrupted.filter((run) => resumeAvailableFor(run, run));
  const recovery = $("recoveryNotice");
  recovery.hidden = interrupted.length === 0;
  if (interrupted.length) {
    recovery.className = "inlineNotice warning";
    recovery.textContent = resumableInterrupted.length
      ? `${resumableInterrupted.length} interrupted run${resumableInterrupted.length === 1 ? " has a verified surface" : "s have verified surfaces"} ready to resume. Full rebuild remains available.`
      : `${interrupted.length} interrupted run${interrupted.length === 1 ? " has" : "s have"} preserved evidence. Rebuild starts from the source photos.`;
  }
  $("runHistory").innerHTML = runs.map((run) => {
    const status = run.product_status && run.product_status !== "not_published" ? run.product_status : run.status || "unknown";
    const tone = productTone(status);
    const resumable = ["action_required", "interrupted", "stopped", "failed", "rejected", "unreferenced", "invalid", "memory_safety_stopped"].includes(status)
      && retryAllowedFor(run, run, run.product || {});
    const checkpointResume = resumable && resumeAvailableFor(run, run);
    const checkpointSupport = resumeSupportFor(run, run);
    const checkpointLabel = String(checkpointSupport.label || "Resume raster stages");
    const checkpointTitle = String(checkpointSupport.reason || "Reuse the verified camera solution and dense surface; rerun DSM, orthomosaic, and QA");
    const canExport = ["accepted", "accepted_with_override"].includes(status);
    return `<article class="runRecord ${escapeHtml(tone)}"><div class="runStateIcon">${icon(canExport ? "check" : ["interrupted", "stopped", "memory_safety_stopped"].includes(status) ? "history" : "alert")}</div><div class="runPrimary"><strong>${escapeHtml(shortPath(run.photos_dir) || run.run_id)}</strong><span>${escapeHtml(userFacingRunMessage(run.message) || humanize(status))}</span></div><div class="runDatum"><span>State</span><strong>${escapeHtml(humanize(status))}</strong></div><div class="runDatum"><span>Engine</span><strong>${escapeHtml(humanize(run.engine))}</strong></div><div class="runDatum"><span>Started</span><strong>${escapeHtml(formatDate(run.started_at))}</strong></div><div class="runActions"><button class="iconButton viewRunButton" type="button" data-run-id="${escapeHtml(run.run_id)}" title="Open run" aria-label="Open run">${icon("external")}</button>${resumable ? `<button class="secondaryButton retryRunButton" type="button" data-run-id="${escapeHtml(run.run_id)}"${isBuildRunning() ? ' disabled title="Stop the active build before rebuilding"' : ' title="Rerun every reconstruction and validation stage from the source photos"'}>${checkpointResume ? "Rebuild" : "Retry"}</button>` : ""}${checkpointResume ? `<button class="primaryButton resumeRunButton" type="button" data-run-id="${escapeHtml(run.run_id)}"${isBuildRunning() ? ' disabled title="Stop the active build before resuming"' : ` title="${escapeHtml(checkpointTitle)}"`}>${escapeHtml(checkpointLabel)}</button>` : ""}</div></article>`;
  }).join("") || `<div class="emptyState">${icon("history")}<strong>No builds yet</strong><span>Your first inspected photo set will appear here when its build starts.</span></div>`;
  $$(".viewRunButton", $("runHistory")).forEach((button) => button.addEventListener("click", () => openHistoricalRun(button.dataset.runId)));
  $$(".retryRunButton", $("runHistory")).forEach((button) => button.addEventListener("click", () => retryRun(button.dataset.runId)));
  $$(".resumeRunButton", $("runHistory")).forEach((button) => button.addEventListener("click", () => retryRun(button.dataset.runId, "resume_post_dense")));
}

function openHistoricalRun(runId) {
  const run = state.runs.find((item) => item.run_id === runId);
  if (!run) return;
  state.selectedRunId = runId;
  state.map = {
    ...(state.map || {}),
    job_id: runId,
    running: false,
    status: run.status,
    stage: run.stage,
    product_status: run.product_status,
    product: run.product,
    message: run.message,
    finished_at: run.finished_at,
    events: run.events || [],
    failure: run.failure || null,
    memory_safety: run.memory_safety || null,
    progress: run.progress || { percent: ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(run.product_status) ? 100 : 0 },
    qa_failures: run.qa_failures || [],
    overrideable_failures: run.overrideable_failures || [],
    restart_support: run.restart_support || null
  };
  switchView("map");
  renderMapStatus(state.map);
  $("resultsBand").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function refreshRuns() {
  try {
    const response = await api("/api/runs/history");
    state.runs = response.runs || [];
    renderRunHistory();
    renderProject();
  } catch (error) {
    toast("Run history unavailable", error.message, "error");
  }
}

function shortPath(path) {
  if (!path) return "";
  const parts = String(path).replace(/\\/g, "/").split("/").filter(Boolean);
  return parts.slice(-2).join("/") || String(path);
}

let accuracyReceipt = null;
let accuracyRun = "";

async function accuracyFile(id) {
  const file = $(id).files[0];
  if (!file) throw new Error("Choose a JSON file first.");
  if (file.size > 5.9 * 1024 * 1024) throw new Error("Use the local assessment command for files above the browser upload limit.");
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(new Error("File could not be read."));
    reader.readAsDataURL(file);
  });
}

async function configureAccuracy(detach) {
  const overrides = {...state.overrides};
  try {
    if (detach) delete overrides.accuracy_plan_id;
    else {
      const file = $("accuracyPlanFile").files[0];
      if (!file) throw new Error("Choose the assessment plan JSON.");
      const plan = JSON.parse(await file.text());
      const result = await api("/api/map/accuracy-plan", {survey_base64: await accuracyFile("accuracySurvey"), plan});
      overrides.accuracy_plan_id = result.plan_id;
    }
    const response = await api("/api/projects/current", {action:"configure", suggested:state.suggestion || {},
      overrides, acknowledgements:state.acknowledgements});
    hydrateProject(response.project);
    if (state.inspection) await refreshPlanEvidence();
  } catch (error) {
    $("accuracyPlanStatus").textContent = error.message;
  }
}

function paintAccuracy(data) {
  accuracyReceipt = data;
  $("accuracyState").textContent = humanize(data.state);
  $("accuracyComponents").textContent = Object.entries(data.components || {}).map(
    ([name, value]) => `${name === "dsm" ? "DSM" : humanize(name)} · ${humanize(value)}`).join(" | ");
  $("accuracyTemplate").disabled = !data.check_ids;
  $("accuracyScore").disabled = !data.check_ids;
}

function showAccuracyReview(runId, product) {
  const visible = Boolean(runId && product && product.accuracy_plan_id);
  $("accuracyReview").hidden = !visible;
  if (!visible) { accuracyRun = ""; accuracyReceipt = null; return; }
  if (accuracyRun === runId) return;
  accuracyRun = runId;
  paintAccuracy({state:"Loading assessment"});
  api("/api/map/accuracy-review", {run_id:runId}).then(data => {
    if (accuracyRun === runId) paintAccuracy(data);
  }).catch(error => { if (accuracyRun === runId) $("accuracyState").textContent = error.message; });
}

function downloadAccuracyTemplate() {
  const data = accuracyReceipt;
  if (!data || !data.check_ids) return;
  const template = {schema:"dronestrata.ortho-pixel-marks/v1", pixel_origin:"gdal-corner",
    raster_sha256:data.raster_sha256.ortho, survey_sha256:data.survey_sha256,
    observer:"", blind_to_survey:false, repeat_observer:"", repeat_blind:false,
    check_roster:data.check_ids, repeat_roster:data.repeat_ids, seam_roster:data.seam_ids, seam_windows:data.seam_windows,
    marks:[], repeat_marks:[], seams:[]};
  downloadBlob({blob:new Blob([JSON.stringify(template, null, 2)], {type:"application/json"}), filename:"raster-marks.json"});
}

async function scoreAccuracy() {
  const runId = accuracyRun;
  try {
    $("accuracyScore").disabled = true;
    const data = await api("/api/map/accuracy-review", {run_id:runId, marks_base64:await accuracyFile("accuracyMarks")});
    if (accuracyRun === runId) paintAccuracy(data);
  } catch (error) {
    if (accuracyRun === runId) $("accuracyState").textContent = error.message;
  } finally {
    if (accuracyRun === runId) $("accuracyScore").disabled = false;
  }
}

function openExpertControls(prefill = {}) {
  const suggestion = state.suggestion || {};
  const visibleOverrides = { ...state.overrides, ...(prefill && typeof prefill === "object" ? prefill : {}) };
  $$('[data-enable-override]').forEach((toggle) => {
    const key = toggle.dataset.enableOverride;
    const control = document.querySelector(`[data-override-control="${key}"]`);
    const enabled = Object.prototype.hasOwnProperty.call(visibleOverrides, key);
    toggle.checked = enabled;
    control.disabled = !enabled;
    toggle.closest(".overrideField").classList.toggle("enabled", enabled);
    const value = enabled ? visibleOverrides[key] : suggestion[key];
    if (value !== undefined && value !== null) control.value = String(value);
    else if (key === "max_threads") control.value = "";
    else if (key === "output_root") control.value = "";
    let hint = toggle.closest(".overrideField").querySelector(".automaticValue");
    if (!hint) {
      hint = document.createElement("small");
      hint.className = "automaticValue";
      toggle.closest(".overrideField").appendChild(hint);
    }
    const suggestedValue = suggestion[key];
    hint.textContent = key === "dsm_fill_distance_m" && (suggestedValue === undefined || suggestedValue === null || suggestedValue === "")
      ? "Automatic: 4 m; one 6 m coverage recovery when needed"
      : key === "photo_selection_policy"
        ? `Automatic: ${Array.isArray(suggestion.excluded_images) && suggestion.excluded_images.length ? `exclude ${suggestion.excluded_images.length} verified redundant or harmful frame${suggestion.excluded_images.length === 1 ? "" : "s"}` : "keep every readable photo"}`
      : suggestedValue === undefined || suggestedValue === null || suggestedValue === ""
        ? "Automatic: hardware default"
        : `Automatic: ${humanize(String(suggestedValue))}`;
  });
  $("expertRiskCheck").checked = false;
  $("expertReason").value = "";
  updateExpertRisk();
  $("expertDialog").showModal();
}

function updateExpertRisk() {
  const suggestion = state.suggestion || {};
  let risky = false;
  let enabledCount = 0;
  $$('[data-enable-override]').forEach((toggle) => {
    if (!toggle.checked) return;
    enabledCount += 1;
    const key = toggle.dataset.enableOverride;
    const control = document.querySelector(`[data-override-control="${key}"]`);
    if (key === "require_utm" && control.value === "false") risky = true;
    if (key === "generate_3d_surface" && control.value === "false") risky = true;
    if (key === "georef_mode" && control.value === "none" && suggestion.georef_mode !== "none") risky = true;
    if (key === "photo_selection_policy" && control.value === "keep_all" && Array.isArray(suggestion.excluded_images) && suggestion.excluded_images.length > 0) risky = true;
    if (key === "min_registration_ratio" && Number(control.value) < Number(suggestion.min_registration_ratio || .8)) risky = true;
    if (key === "dsm_fill_distance_m") risky = true;
  });
  $("expertRisk").hidden = !risky;
  $("expertDialog").dataset.risky = risky ? "true" : "false";
  $("expertDialog").dataset.overrideCount = String(enabledCount);
  $("expertIntro").textContent = enabledCount ? `${enabledCount} automatic value${enabledCount === 1 ? " is" : "s are"} being replaced.` : "Automatic settings are active. Enable only values you want to replace.";
  $("applyExpertButton").textContent = enabledCount ? `Apply ${enabledCount} override${enabledCount === 1 ? "" : "s"}` : "Use automatic plan";
  $("expertAckTitle").textContent = "I understand these values can produce an unpublishable or lower-confidence candidate.";
  $("expertAckDetail").textContent = "The original recommendation, changed values, and reason remain in the run record.";
}

function readOverrideValue(key, control) {
  if (["max_threads"].includes(key)) return Number(control.value);
  if (["min_registration_ratio", "ortho_resolution_m", "dsm_fill_distance_m"].includes(key)) return Number(control.value);
  if (["require_utm", "generate_3d_surface"].includes(key)) return control.value === "true";
  return control.value;
}

async function applyExpertControls(event) {
  event.preventDefault();
  const overrides = state.overrides.accuracy_plan_id ? {accuracy_plan_id: state.overrides.accuracy_plan_id} : {};
  $$('[data-enable-override]').forEach((toggle) => {
    if (!toggle.checked) return;
    const key = toggle.dataset.enableOverride;
    const control = document.querySelector(`[data-override-control="${key}"]`);
    const value = readOverrideValue(key, control);
    if (value !== "" && value !== null && !(typeof value === "number" && !Number.isFinite(value))) overrides[key] = value;
  });
  const effective = { ...(state.suggestion || {}), ...overrides };
  if (effective.georef_mode === "gcp" && effective.engine !== "micmac") {
    toast("Ground control needs MicMac", "Enable the Engine override and choose MicMac CPU for this ground-control workflow.", "warning");
    document.querySelector('[data-enable-override="engine"]').focus();
    return;
  }
  if (effective.georef_mode === "gcp" && !effective.accuracy_plan_id && (!effective.gcp_def || !effective.gcp_meas)) {
    toast("Ground-control files required", "Enable both GCP file controls and provide the coordinate and image-measurement XML paths.", "warning");
    document.querySelector('[data-enable-override="gcp_def"]').focus();
    return;
  }
  if (effective.georef_mode !== "gcp" && (overrides.gcp_def || overrides.gcp_meas)) {
    toast("Ground-control source is not selected", "Choose Ground control as the georeference source or disable the unused GCP files.", "warning");
    document.querySelector('[data-enable-override="georef_mode"]').focus();
    return;
  }
  const risky = $("expertDialog").dataset.risky === "true";
  const reason = $("expertReason").value.trim();
  if (risky && (!$("expertRiskCheck").checked || reason.length < 8)) {
    toast("Explicit acknowledgement required", "Confirm the consequence and record the operational reason.", "warning");
    return;
  }
  const preservedAcknowledgements = state.acknowledgements.filter((item) => item && !["expert_recommendation_override", "expert_risk_override"].includes(item.code));
  const acknowledgements = risky ? [...preservedAcknowledgements, {
    code: "expert_risk_override",
    confirmed: true,
    decision: "accepted-risk",
    reason,
    fields: Object.keys(overrides),
    recorded_at: new Date().toISOString()
  }] : preservedAcknowledgements;
  const applyButton = $("applyExpertButton");
  try {
    $("expertForm").setAttribute("aria-busy", "true");
    applyButton.disabled = true;
    applyButton.textContent = "Applying";
    const response = await api("/api/projects/current", {
      action: "configure",
      suggested: state.suggestion || {},
      overrides,
      acknowledgements
    });
    state.overrides = overrides;
    state.acknowledgements = acknowledgements;
    hydrateProject(response.project);
    if (state.inspection) {
      state.preflight = null;
      await refreshPlanEvidence();
    }
    $("expertDialog").close();
    renderDependencies();
    renderPlan();
    toast(Object.keys(overrides).length ? "Expert overrides applied" : "Automatic settings restored", Object.keys(overrides).length ? "Only explicitly enabled controls will be sent to the build." : "Hardware-aware recommendations are active.", "success");
  } catch (error) {
    toast("Could not save overrides", error.message, "error", 0);
  } finally {
    $("expertForm").setAttribute("aria-busy", "false");
    applyButton.disabled = false;
    if ($("expertDialog").open) updateExpertRisk();
  }
}

function resetExpertControls() {
  $$('[data-enable-override]').forEach((toggle) => {
    toggle.checked = false;
    const control = document.querySelector(`[data-override-control="${toggle.dataset.enableOverride}"]`);
    control.disabled = true;
    toggle.closest(".overrideField").classList.remove("enabled");
  });
  $("expertRiskCheck").checked = false;
  $("expertReason").value = "";
  updateExpertRisk();
}

function confirmAction({ kicker = "Confirmation", title, detail, confirmLabel = "Approve", danger = false }) {
  const dialog = $("approvalDialog");
  dialog.returnValue = "cancel";
  $("approvalPhraseWrap").hidden = true;
  $("approvalExactWrap").hidden = true;
  $("approvalPhrase").value = "";
  $("approvalExactInput").value = "";
  $("approvalPhrase").oninput = null;
  $("approvalKicker").textContent = kicker;
  $("approvalTitle").textContent = title;
  $("approvalBody").innerHTML = `<strong>${escapeHtml(title)}</strong><span>${escapeHtml(detail || "")}</span>`;
  $("approvalConfirm").textContent = confirmLabel;
  $("approvalConfirm").className = danger ? "primaryButton danger" : "primaryButton";
  $("approvalConfirm").disabled = false;
  dialog.showModal();
  return new Promise((resolve) => {
    const handleClose = () => {
      dialog.removeEventListener("close", handleClose);
      resolve(dialog.returnValue === "confirm");
    };
    dialog.addEventListener("close", handleClose);
  });
}

function confirmWithExactPhrase({ kicker = "Confirmation", title, detail, confirmLabel = "Approve", placeholder = "Operational reason", requiredPhrase }) {
  const dialog = $("approvalDialog");
  const input = $("approvalPhrase");
  const exactInput = $("approvalExactInput");
  dialog.returnValue = "cancel";
  $("approvalKicker").textContent = kicker;
  $("approvalTitle").textContent = title;
  $("approvalBody").innerHTML = `<strong>${escapeHtml(title)}</strong><span>${escapeHtml(detail || "")}</span>`;
  $("approvalPhraseWrap").hidden = false;
  $("approvalPhraseLabel").textContent = "Operational reason";
  input.value = "";
  input.placeholder = placeholder;
  $("approvalExactWrap").hidden = false;
  $("approvalExactText").textContent = requiredPhrase;
  exactInput.value = "";
  $("approvalConfirm").textContent = confirmLabel;
  $("approvalConfirm").className = "primaryButton danger";
  $("approvalConfirm").disabled = true;
  const validate = () => { $("approvalConfirm").disabled = input.value.trim().length < 8 || exactInput.value !== requiredPhrase; };
  input.oninput = validate;
  exactInput.oninput = validate;
  dialog.showModal();
  input.focus();
  return new Promise((resolve) => {
    const handleClose = () => {
      dialog.removeEventListener("close", handleClose);
      input.oninput = null;
      exactInput.oninput = null;
      $("approvalPhraseWrap").hidden = true;
      $("approvalExactWrap").hidden = true;
      $("approvalConfirm").disabled = false;
      resolve(dialog.returnValue === "confirm" ? { reason: input.value.trim(), phrase: exactInput.value } : null);
    };
    dialog.addEventListener("close", handleClose);
  });
}

async function openFilePicker(kind, target) {
  state.picker = { kind, target, path: "", parent: "", selected: "" };
  $("filePickerTitle").textContent = kind === "waypoints" ? "Choose waypoint folder" : kind === "outputs" ? "Choose output folder" : "Choose photo folder";
  $("filePickerDialog").showModal();
  $("pickerMessage").textContent = "Loading server locations";
  try {
    const response = await api("/api/files/locations");
    const roots = response.roots || [];
    $("locationRoots").innerHTML = roots.map((root) => {
      const label = root.label === "Reference photos" ? UI_COPY.reference : root.label;
      return `<button type="button" data-root-path="${escapeHtml(root.path)}" title="${escapeHtml(root.description || "")}">${escapeHtml(label)}</button>`;
    }).join("");
    $$('[data-root-path]', $("locationRoots")).forEach((button) => button.addEventListener("click", () => listPickerDirectory(button.dataset.rootPath)));
    const preferred = roots.find((root) => root.kind === kind) || roots.find((root) => root.label === "Home folder") || roots[0];
    await listPickerDirectory((preferred && preferred.path) || "");
  } catch (error) {
    $("pickerMessage").textContent = error.message;
  }
}

async function listPickerDirectory(path) {
  if (!path) return;
  $("pickerMessage").textContent = "Reading folder";
  $("pickerEntries").innerHTML = "";
  try {
    const response = await api("/api/files/list", { path, kind: state.picker.kind });
    if (!response.ok) throw new Error(response.error || "Folder could not be opened.");
    state.picker.path = response.path;
    state.picker.parent = response.parent || "";
    state.picker.selected = response.path;
    $("pickerPath").value = response.path;
    $("pickerUpButton").disabled = !response.parent;
    const entries = response.entries || [];
    $("pickerEntries").innerHTML = entries.map((entry) => `<button class="pickerEntry" type="button" role="option" data-entry-path="${escapeHtml(entry.path)}" data-entry-dir="${entry.is_dir ? "true" : "false"}">${icon(entry.is_dir ? "folder" : "image")}<strong>${escapeHtml(entry.name)}</strong><span>${entry.is_dir ? "Folder" : escapeHtml(formatBytes(entry.size_bytes))}</span>${entry.is_dir ? icon("chevron") : ""}</button>`).join("") || `<div class="inlineNotice">No matching folders or files here.</div>`;
    $$(".pickerEntry", $("pickerEntries")).forEach((button) => button.addEventListener("click", () => {
      if (button.dataset.entryDir === "true") listPickerDirectory(button.dataset.entryPath);
    }));
    $("pickerMessage").textContent = response.truncated ? "Showing the first 500 entries." : `${entries.length} matching item${entries.length === 1 ? "" : "s"}`;
  } catch (error) {
    $("pickerMessage").textContent = error.message;
  }
}

function selectPickerFolder() {
  const path = state.picker.selected || state.picker.path;
  if (!path) return;
  const target = $(state.picker.target);
  if (target) target.value = path;
  $("filePickerDialog").close();
  if (state.picker.kind === "photos") inspectPhotos();
  if (state.picker.kind === "waypoints") {
    invalidateDjiPreview();
    renderDjiAvailability();
  }
}

function openAboutDialog() {
  const status = state.projectStatus || {};
  $("aboutVersion").textContent = status.version ? `dronestrata ${status.version}` : "dronestrata";
  $("aboutLicense").textContent = String(status.license || "AGPL-3.0-or-later");
  const sourceUrl = String(status.source_url || "");
  if (sourceUrl.startsWith("https://")) {
    $("aboutSourceLink").href = sourceUrl;
    $("aboutSourceLink").firstChild.textContent = sourceUrl.replace(/^https:\/\//, "");
  }
  $("aboutDialog").returnValue = "cancel";
  $("aboutDialog").showModal();
}

async function openProjectDialog() {
  if (isBuildRunning()) {
    toast("Stop the current build first", "Project switching is available as soon as the active engine stops.", "warning", 7000);
    return;
  }
  $("projectDialog").returnValue = "cancel";
  $("projectDialog").showModal();
  $("newProjectName").value = "";
  renderRecentProjects();
  await refreshProjects();
}

async function refreshProjects() {
  $("recentProjectsStatus").textContent = "Refreshing";
  try {
    const response = await api("/api/projects");
    state.recentProjects = response.projects || [];
    renderRecentProjects();
  } catch (error) {
    $("recentProjectsStatus").textContent = "Unavailable";
    $("recentProjectsList").innerHTML = `<div class="projectListEmpty">${escapeHtml(error.message)}</div>`;
  }
}

function renderRecentProjects() {
  const projects = state.recentProjects || [];
  const currentId = state.project && state.project.project_id;
  $("recentProjectsStatus").textContent = projects.length ? `${projects.length} saved` : "None yet";
  $("recentProjectsList").innerHTML = projects.map((project) => {
    const current = project.current === true || project.project_id === currentId;
    const dataset = project.dataset || {};
    const photoCount = project.image_count || dataset.image_count || (dataset.inspection || {}).image_count;
    const detail = [photoCount ? `${photoCount} photos` : "No photos", project.run_count !== undefined ? `${project.run_count} runs` : null].filter(Boolean).join(" · ");
    return `<div class="recentProjectRow"><div><strong>${escapeHtml(project.name || "Untitled mapping project")}</strong><span>${escapeHtml(detail)}</span></div><time>${escapeHtml(formatDate(project.updated_at))}</time>${current ? '<span class="currentProjectMark">Current</span>' : `<button class="secondaryButton openProjectButton" type="button" data-project-id="${escapeHtml(project.project_id)}" data-current="false">Open</button>`}</div>`;
  }).join("") || `<div class="projectListEmpty">This project will appear here after its first save.</div>`;
  $$(".openProjectButton", $("recentProjectsList")).forEach((button) => button.addEventListener("click", () => openProject(button.dataset.projectId)));
  renderWorkspaceMutations();
}

async function openProject(projectId) {
  if (!projectId || isBuildRunning()) return;
  try {
    setBusy("project", true);
    const response = await api("/api/projects/current", { action: "open", project_id: projectId });
    hydrateProject(response.project);
    state.runs = [];
    state.map = state.liveMap = null;
    $("projectDialog").close("opened");
    await refreshEverything({ quiet: true });
    switchView("map");
    toast("Project opened", (state.project && state.project.name) || "Project workspace restored.", "success");
  } catch (error) {
    toast("Project not opened", error.message, "error", 0);
  } finally {
    setBusy("project", false);
  }
}

async function createProject(event) {
  event.preventDefault();
  if (isBuildRunning()) {
    $("projectDialog").close("cancel");
    toast("Stop the current build first", "The live run stays attached to this project until it stops.", "warning", 7000);
    return;
  }
  const name = $("newProjectName").value.trim();
  if (!name) return;
  try {
    const response = await api("/api/projects/current", { action: "new", name });
    state.project = response.project;
    state.runs = [];
    state.map = null;
    state.liveMap = null;
    state.inspection = null;
    state.suggestion = null;
    state.plan = null;
    state.preflight = null;
    state.overrides = {};
    state.acknowledgements = [];
    state.capture = null;
    state.captureOverrideDirty = false;
    state.mission = null;
    state.selectedRunId = null;
    state.diagnoses.clear();
    state.diagnosisPending.clear();
    state.diagnosisErrors.clear();
    $("photosDir").value = "";
    $("projectDialog").close();
    switchView("map");
    renderAll();
    toast("Project created", name, "success");
  } catch (error) {
    toast("Project not created", error.message, "error", 0);
  }
}

async function refreshEverything(options = {}) {
  $("refreshButton").disabled = true;
  try {
    const [project, runs, map, dependencies, mission, projects] = await Promise.all([
      api("/api/projects/current"), api("/api/runs/history"), api("/api/map/status"), api("/api/dependencies/status"), api("/api/project/mission"), api("/api/projects")
    ]);
    hydrateProject(project.project);
    state.runs = runs.runs || [];
    adoptMapSnapshot(sanitizeMapForProject(map, state.runs));
    hydrateDependencies(dependencies);
    state.mission = mission;
    state.recentProjects = projects.projects || [];
    renderAll();
    if (!options.quiet) toast("Workspace refreshed", "Durable project and run evidence are current.", "success", 2500);
  } catch (error) {
    toast("Refresh failed", error.message, "error");
  } finally {
    $("refreshButton").disabled = false;
  }
}

function bindEvents() {
  $$('[data-view-target]').forEach((button) => button.addEventListener("click", () => switchView(button.dataset.viewTarget)));
  $$(".closeDialog").forEach((button) => button.addEventListener("click", () => button.closest("dialog").close("cancel")));
  $("refreshButton").addEventListener("click", refreshEverything);
  $("refreshRunsButton").addEventListener("click", refreshRuns);
  $("refreshMissionButton").addEventListener("click", refreshMission);
  $("pathForm").addEventListener("submit", (event) => { event.preventDefault(); inspectPhotos(); });
  $("browsePhotosButton").addEventListener("click", () => openFilePicker("photos", "photosDir"));
  $("chooseConvertedButton").addEventListener("click", () => openFilePicker("photos", "photosDir"));
  $("combineSurveysButton").addEventListener("click", acknowledgeSeparateSurveys);
  $("uploadFolderButton").addEventListener("click", () => $("photoFolderUpload").click());
  $("uploadFilesButton").addEventListener("click", () => $("photoFilesUpload").click());
  $("datasetDrop").addEventListener("click", () => {
    if (photoInputLocked()) return;
    $("photoFilesUpload").click();
  });
  $("datasetDrop").addEventListener("keydown", (event) => {
    if (!["Enter", " "].includes(event.key)) return;
    event.preventDefault();
    if (!photoInputLocked()) $("photoFilesUpload").click();
  });
  ["dragenter", "dragover"].forEach((name) => $("datasetDrop").addEventListener(name, (event) => { event.preventDefault(); if ($("datasetDrop").getAttribute("aria-disabled") !== "true") $("datasetDrop").classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((name) => $("datasetDrop").addEventListener(name, (event) => { event.preventDefault(); $("datasetDrop").classList.remove("dragging"); }));
  $("datasetDrop").addEventListener("drop", (event) => { if (!photoInputLocked()) uploadPhotos(event.dataTransfer.files); });
  $("photoFolderUpload").addEventListener("change", (event) => uploadPhotos(event.target.files));
  $("photoFilesUpload").addEventListener("change", (event) => uploadPhotos(event.target.files));
  $("cancelPhotoActivity").addEventListener("click", () => { if (state.uploadRequest) state.uploadRequest.abort(); });
  $("cancelDependencyInstall").addEventListener("click", cancelDependencyInstall);
  $("buildMapButton").addEventListener("click", startBuild);
  $$('input[name="mapDetail"]').forEach((radio) => radio.addEventListener("change", applyMapDetailChoice));
  $("storageOverrideButton").addEventListener("click", acknowledgeLowDiskAndBuild);
  $("stopBuildButton").addEventListener("click", stopBuild);
  $("retryButton").addEventListener("click", () => retryRun($("retryButton").dataset.runId));
  $("failureRetryButton").addEventListener("click", () => retryRun($("failureRetryButton").dataset.runId));
  $("resumeButton").addEventListener("click", () => retryRun($("resumeButton").dataset.runId, "resume_post_dense"));
  $("failureGenericResumeButton").addEventListener("click", () => retryRun($("failureGenericResumeButton").dataset.runId, "resume_post_dense"));
  $("failureResumeButton").addEventListener("click", () => {
    const button = $("failureResumeButton");
    if (button.dataset.recoveryAction === "retry_with_dsm_fill_distance") {
      retryWithDsmFillDistance(button.dataset.runId, {
        code: button.dataset.recoveryAction,
        resume_mode: "resume_post_dense",
        dsm_fill_distance_m: Number(button.dataset.dsmFillDistance)
      });
      return;
    }
    retryRun(button.dataset.runId, "resume_post_dense");
  });
  $("failureExpertButton").addEventListener("click", () => {
    const status = state.map || {};
    const run = durableActiveRun() || {};
    const failure = pipelineFailureFor(status, run, status.product || run.product || {}) || {};
    const evidence = failure.evidence && typeof failure.evidence === "object" ? failure.evidence : {};
    const action = (Array.isArray(failure.actions) ? failure.actions : []).find((item) => item && item.code === "change_resolution");
    const recommended = Number(evidence.recommended_resolution_m ?? failure.recommended_resolution_m ?? (action && action.resolution_m));
    openExpertControls(Number.isFinite(recommended) && recommended > 0 ? { ortho_resolution_m: recommended } : {});
  });
  $("diagnoseRunButton").addEventListener("click", () => requestRunDiagnosis($("diagnoseRunButton").dataset.runId));
  $("expertButton").addEventListener("click", () => openExpertControls());
  $("expertForm").addEventListener("submit", applyExpertControls);
  $("resetExpertButton").addEventListener("click", resetExpertControls);
  $$('[data-enable-override]').forEach((toggle) => toggle.addEventListener("change", () => {
    const control = document.querySelector(`[data-override-control="${toggle.dataset.enableOverride}"]`);
    control.disabled = !toggle.checked;
    toggle.closest(".overrideField").classList.toggle("enabled", toggle.checked);
    updateExpertRisk();
  }));
  $$('[data-override-control]').forEach((control) => control.addEventListener("change", updateExpertRisk));
  $("qaOverrideForm").addEventListener("submit", submitQaOverride);
  $("baselineButton").addEventListener("click", lockBaseline);
  $("accuracyAdmit").addEventListener("click", () => configureAccuracy(false));
  $("accuracyClear").addEventListener("click", () => configureAccuracy(true));
  $("accuracyTemplate").addEventListener("click", downloadAccuracyTemplate);
  $("accuracyScore").addEventListener("click", scoreAccuracy);
  $("exportPackageButton").addEventListener("click", openExportDialog);
  $("exportForm").addEventListener("submit", exportPackage);
  $("newProjectButton").addEventListener("click", openProjectDialog);
  $("aboutButton").addEventListener("click", openAboutDialog);
  $("projectIdentity").addEventListener("click", openProjectDialog);
  $("projectForm").addEventListener("submit", createProject);
  $("openPlannerButton").addEventListener("click", openPlanner);
  $("closePlannerButton").addEventListener("click", () => $("plannerDialog").close());
  $("plannerDialog").addEventListener("close", () => {
    notifyPlannerVisibility(false);
    refreshMission().catch(() => {});
  });
  $("plannerRefreshMission").addEventListener("click", async () => {
    await refreshMission();
    $("plannerDialog").close();
    toast(activeMissionIsValid() ? "Mission attached" : "No validated export found", activeMissionIsValid() ? "The exact exported mission is now active for capture and DJI Fly handoff." : "Export the flight in the designer, then use it here.", activeMissionIsValid() ? "success" : "warning", 6500);
  });
  $("downloadMissionButton").addEventListener("click", downloadMission);
  $("analyzeCaptureButton").addEventListener("click", analyzeCapture);
  $("exportRetakeButton").addEventListener("click", exportRetakeMission);
  $("overrideRetakeAltitude").addEventListener("change", () => { $("retakeAltitudeFields").hidden = !$("overrideRetakeAltitude").checked; });
  $("overrideRetakeAltitude").addEventListener("change", markCaptureOverrideDirty);
  $("retakeAltitudeM").addEventListener("input", markCaptureOverrideDirty);
  $("retakeAltitudeReason").addEventListener("input", markCaptureOverrideDirty);
  $("compareActiveMission").addEventListener("change", () => {
    $("captureMissionLink").textContent = $("compareActiveMission").checked ? "Coverage will match the exact active mission." : "Standalone photo coverage will ignore the active mission for this check.";
  });
  $("browseWaypointButton").addEventListener("click", () => openFilePicker("waypoints", "waypointRoot"));
  $("discoverWaypointButton").addEventListener("click", discoverWaypoint);
  $("previewDjiButton").addEventListener("click", previewDjiLoad);
  $("applyDjiButton").addEventListener("click", applyDjiLoad);
  $("rollbackDjiButton").addEventListener("click", rollbackDji);
  $("waypointRoot").addEventListener("input", () => { invalidateDjiPreview(); renderDjiAvailability(); });
  $("pickerGoButton").addEventListener("click", () => listPickerDirectory($("pickerPath").value.trim()));
  $("pickerPath").addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); listPickerDirectory($("pickerPath").value.trim()); } });
  $("pickerUpButton").addEventListener("click", () => listPickerDirectory(state.picker.parent));
  $("selectFolderButton").addEventListener("click", selectPickerFolder);
  $("pickerEntries").addEventListener("keydown", (event) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
    const entries = $$(".pickerEntry", $("pickerEntries"));
    if (!entries.length) return;
    event.preventDefault();
    const current = Math.max(0, entries.indexOf(document.activeElement));
    const target = event.key === "Home" ? 0 : event.key === "End" ? entries.length - 1 : event.key === "ArrowDown" ? Math.min(entries.length - 1, current + 1) : Math.max(0, current - 1);
    entries[target].focus();
  });
  $$("dialog").forEach((dialog) => dialog.addEventListener("click", (event) => {
    if (event.target === dialog && dialog.id !== "plannerDialog") dialog.close("cancel");
  }));
  $$("dialog").forEach((dialog) => dialog.addEventListener("cancel", () => { dialog.returnValue = "cancel"; }));
}

export { verifyDecodedPreview };

bootstrap();
