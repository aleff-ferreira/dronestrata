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
  picker: { kind: "photos", target: "photosDir", path: "", parent: "", selected: "" },
  pollTimer: null,
  eventSource: null,
  pollSequence: 0
};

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
  coverage_within_footprint_union: "Survey coverage",
  coverage_of_canvas: "Canvas coverage",
  largest_fragment_fraction: "Largest connected area",
  dsm_raw_fill_fraction: "Raw DSM support",
  dsm_bounded_support_fraction: "Bounded DSM support",
  sharpness_laplacian_var: "Sharpness",
  seam_visibility_ratio: "Seam visibility",
  local_displacement_p90_m: "Local displacement p90",
  registration_ratio: "Photos registered",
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

function formatMetric(key, value) {
  if (value === null || value === undefined) return "Not measured";
  if (Array.isArray(value)) return value.map((item) => Number(item).toFixed(0)).join(" / ");
  if (typeof value === "string") return value;
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return String(value);
  if (["coverage_within_footprint_union", "coverage_of_canvas", "largest_fragment_fraction", "dsm_raw_fill_fraction", "dsm_bounded_support_fraction", "registration_ratio"].includes(key)) {
    return `${(numeric * 100).toFixed(1)}%`;
  }
  if (key === "local_displacement_p90_m") return `${numeric.toFixed(2)} m`;
  if (key === "seam_visibility_ratio") return numeric.toFixed(2);
  if (key === "mean_overlap_where_valid") return `${numeric.toFixed(1)} views`;
  return numeric >= 100 ? numeric.toFixed(0) : numeric.toFixed(2).replace(/\.00$/, "");
}

function metricCard(label, value, tone = "") {
  return `<div class="metric ${escapeHtml(tone)}"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value ?? "-")}</strong></div>`;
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
  if (state.sessionToken) headers["X-Dronesuit-Token"] = state.sessionToken;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers,
    credentials: "same-origin",
    body: body === undefined ? undefined : JSON.stringify(body)
  });
  if (!response.ok) {
    const error = await response.json().catch(async () => ({ error: (await response.text().catch(() => "")) || response.statusText }));
    throw new ApiError(error.error || error.message || response.statusText || `Request failed (${response.status})`, response.status, error);
  }
  if (options.responseType === "blob") {
    const disposition = response.headers.get("Content-Disposition") || "";
    const utfMatch = disposition.match(/filename\*=UTF-8''([^;]+)/i);
    const plainMatch = disposition.match(/filename="?([^";]+)"?/i);
    const filename = decodeURIComponent((utfMatch && utfMatch[1]) || (plainMatch && plainMatch[1]) || options.filename || "dronesuit-download");
    return { blob: await response.blob(), filename };
  }
  return response.json();
}

function apiFormWithProgress(path, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    state.uploadRequest = request;
    request.open("POST", path);
    request.responseType = "json";
    if (state.sessionToken) request.setRequestHeader("X-Dronesuit-Token", state.sessionToken);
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
  if (active) state.busy.add(key);
  else state.busy.delete(key);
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
    throw new Error(payload.error || "This browser is not paired with the local dronesuit server.");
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
    if (results[2].status === "fulfilled") state.map = state.liveMap = results[2].value;
    if (results[3].status === "fulfilled") hydrateDependencies(results[3].value);
    if (results[4].status === "fulfilled") state.projectStatus = results[4].value;
    if (results[5].status === "fulfilled") state.mission = results[5].value;
    if (results[6].status === "fulfilled") state.recentProjects = results[6].value.projects || [];
    state.map = state.liveMap = sanitizeMapForProject(state.liveMap, state.runs);
    if (state.inspection && !inspectionBlockers().length) {
      await refreshPlanEvidence({ bootstrap: true }).catch(() => {});
    }
    renderAll();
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

function renderDataset() {
  const inspection = state.inspection;
  if (!inspection) {
    $("datasetEvidence").hidden = true;
    $("preflightBand").hidden = true;
    setBadge($("datasetStatus"), "Not selected", "neutral");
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
  const valid = imageCount >= 3 && rawCount === 0 && structuralBlockers.length === 0;
  $("preflightBand").hidden = structuralBlockers.length > 0;
  setBadge($("datasetStatus"), rawCount ? "Conversion required" : structuralBlockers.length ? "Input blocked" : valid ? `${imageCount} photos` : "Needs photos", valid ? "ok" : "bad");
  $("datasetLead").textContent = inspection.path || "Selected photo folder";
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
  $("dependencyActivityMessage").textContent = job.message || humanize((job.progress || {}).stage) || "Installing into dronesuit's local tool environment.";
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
  const decisions = [
    ["Engine", engineNames[engine] || humanize(engine), engine === "colmap" ? "GPU reconstruction" : engine === "micmac" ? "Hardened local CPU" : "Local fallback"],
    ["Reference", georef === "exif" ? "Photo GPS to UTM" : georef === "gcp" ? "Ground control to UTM" : "Unreferenced", effective.require_utm === false ? "UTM check disabled" : "UTM required"],
    ["Surface", humanize(effective.dense_quality || "balanced"), effective.generate_3d_surface === false ? "Orientation diagnostic only" : "DSM plus true ortho"],
    ["Matching", humanize(effective.tiepoint_profile || "standard"), humanize(effective.neighbor_strategy || "sequential")],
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
    : dependencyBlockers().length
      ? "Engine setup required"
      : storageNeedsDecision
        ? "Storage decision required"
        : estimate ? `Estimated ${formatDuration(estimate)}` : `${state.inspection.image_count} photos ready`;
  $("planReason").textContent = hardware.engine_gpu && hardware.engine_gpu.reason ? hardware.engine_gpu.reason : "Hardware, metadata, terrain, and texture checks set the processing path.";
  renderBuildAvailability();
}

function renderBuildAvailability() {
  const blockers = dependencyBlockers();
  const enoughPhotos = Number((state.inspection || {}).image_count || 0) >= 3;
  const extensions = (state.inspection || {}).extensions || {};
  const rawBlocked = Number((state.inspection || {}).raw_photo_count || extensions[".dng"] || extensions.dng || 0) > 0 || ((state.inspection || {}).preflight_blockers || []).some((item) => item.code === "raw_conversion_required");
  const storage = storageReport();
  const storageBlocked = Boolean(storage && storage.ok === false && !hasAcknowledgement("low_disk_space"));
  const running = isBuildRunning();
  const structuralBlocked = inspectionBlockers().length > 0;
  const separateSurveyBlocked = separateSurveyDecisionRequired();
  const busy = state.busy.size > 0 || Boolean(state.dependencyJob);
  const ready = enoughPhotos && !rawBlocked && !structuralBlocked && !separateSurveyBlocked && !storageBlocked && blockers.length === 0 && !running && !busy;
  $("buildMapButton").disabled = !ready;
  $("buildMapButton").querySelector("span").textContent = running ? "Build running" : "Build Map";
  $("expertButton").disabled = running || busy;
  if (running) {
    setBadge($("preflightStatus"), "Build active", "running");
  } else if (blockers.length || rawBlocked || structuralBlocked || separateSurveyBlocked || storageBlocked) {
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

async function startBuild() {
  if (!state.inspection) return inspectPhotos();
  try {
    setBusy("start", true);
    $("buildMapButton").querySelector("span").textContent = "Starting";
    showActivity("Verifying photo identity", null, "Hashing the selected photos before a new run is created.");
    const payload = {
      photos_dir: $("photosDir").value.trim(),
      config: { ...state.overrides },
      acknowledgements: currentAcknowledgements(),
      strong_fingerprint: true
    };
    const response = await api("/api/map/start", payload);
    state.map = state.liveMap = response.status || response;
    state.selectedRunId = state.map.job_id || null;
    renderMapStatus(state.map);
    await refreshDurableState();
    scheduleMapPoll(900);
    toast("Map build started", `${state.map.image_count || state.inspection.image_count} photos queued.`, "success");
    $("buildBand").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    if (handleSeparateSurveyBuildError(error)) {
      // The full-set choice remains available next to the detected survey subsets.
    } else if (error instanceof ApiError && error.status === 507 && error.payload && error.payload.error_code === "low_disk_space") {
      state.preflight = error.payload.preflight || state.preflight;
      renderStoragePreflight();
      const accepted = await acknowledgeLowDisk();
      if (accepted) window.setTimeout(startBuild, 0);
    } else {
      toast("Build could not start", error.message, "error", 0);
    }
  } finally {
    setBusy("start", false);
    $("buildMapButton").querySelector("span").textContent = "Build Map";
    renderBuildAvailability();
    hideActivity(500);
  }
}

async function stopBuild() {
  const approved = await confirmAction({
    kicker: "Active build",
    title: "Stop map build?",
    detail: "The current process is stopped cleanly. Its logs and evidence stay preserved; Retry starts a fresh run.",
    confirmLabel: "Stop build",
    danger: true
  });
  if (!approved) return;
  try {
    const response = await api("/api/map/stop", {});
    state.liveMap = response.status || { ...(state.liveMap || state.map), stop_requested: true, message: response.message };
    if (!state.selectedRunId || state.selectedRunId === state.liveMap.job_id) state.map = state.liveMap;
    renderMapStatus(state.map);
    toast("Stop requested", "The active engine is terminating cleanly.", "warning");
  } catch (error) {
    toast("Stop request failed", error.message, "error", 0);
  }
}

async function retryRun(runId) {
  if (isBuildRunning()) {
    toast("A build is already active", "Stop the current build before starting a Retry.", "warning", 7000);
    return;
  }
  try {
    setBusy("retry", true);
    const response = await api("/api/map/resume", { run_id: runId, overrides: { ...state.overrides }, acknowledgements: currentAcknowledgements() });
    state.map = state.liveMap = response.status || response;
    state.selectedRunId = state.map.job_id || null;
    renderMapStatus(state.map);
    await refreshDurableState();
    switchView("map");
    scheduleMapPoll(900);
    toast("New build started", "The prior run remains preserved as evidence.", "success");
  } catch (error) {
    if (handleSeparateSurveyBuildError(error)) {
      // Retry remains pending until the operator chooses a subset or the full set.
    } else if (error instanceof ApiError && error.status === 507 && error.payload && error.payload.error_code === "low_disk_space") {
      state.preflight = error.payload.preflight || state.preflight;
      renderStoragePreflight();
      const accepted = await acknowledgeLowDisk();
      if (accepted) window.setTimeout(() => retryRun(runId), 0);
    } else {
      toast("Retry failed", error.message, "error", 0);
    }
  } finally {
    setBusy("retry", false);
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

function renderProgress(status) {
  const progress = status.progress || {};
  const percent = Math.max(0, Math.min(100, Number(progress.percent || 0)));
  $("progressPercent").textContent = `${percent.toFixed(percent % 1 ? 1 : 0)}%`;
  $("progressFill").style.width = `${percent}%`;
  $("buildProgressTrack").setAttribute("aria-valuenow", String(Math.round(percent)));
  $("progressEta").textContent = progress.estimate_label || (status.running ? "Estimating" : formatDuration(progress.elapsed_seconds));
  $("progressDetail").textContent = progress.detail || status.message || "Waiting for engine evidence.";
  const counters = progress.counters || {};
  const labels = {
    working_images: "Working photos",
    planned_pairs: "Planned pairs",
    matched_pairs: "Matched pairs",
    oriented_images: "Oriented photos",
    geo_images: "Referenced photos",
    depth_maps: "Depth maps",
    dense_tiles: "Surface tiles"
  };
  $("liveCounters").innerHTML = Object.entries(counters).filter(([, value]) => Number(value) > 0).slice(0, 7).map(([key, value]) => `<span>${escapeHtml(labels[key] || humanize(key))}<strong>${escapeHtml(value)}</strong></span>`).join("");
  renderStageTrack(progress.current_stage || status.stage || "ready");
}

function renderStageTrack(currentStage) {
  const canonical = {
    calibrate_camera: "solve_cameras",
    refine_alignment: "solve_cameras",
    merge_alignment: "solve_cameras",
    dense: "build_surface",
    orthomosaic: "build_orthomosaic",
    qa: "inspect_outputs"
  }[currentStage] || currentStage;
  const currentIndex = Math.max(0, stageDefinitions.findIndex(([key]) => key === canonical));
  $("stageTrack").innerHTML = stageDefinitions.map(([key, label], index) => `<li class="${key === canonical ? "active" : index < currentIndex ? "done" : ""}"${key === canonical ? ' aria-current="step"' : ""}><span>${String(index + 1).padStart(2, "0")}</span><strong>${escapeHtml(label)}</strong></li>`).join("");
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
    message: durable.message,
    product_status: durable.product_status,
    product: durable.product,
    progress: durable.progress || status.progress,
    qa_failures: durable.qa_failures || status.qa_failures,
    overrideable_failures: durable.overrideable_failures || status.overrideable_failures,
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
  $("buildMessage").textContent = display.message || (running ? "Processing the selected photo set." : "Run evidence is available.");
  setBadge($("buildStateBadge"), running ? humanize(display.stage || "running") : humanize(display.status || productStatus), running ? "running" : productTone(productStatus !== "not_published" ? productStatus : display.status));
  renderProgress(display);
  renderEvents(display.events || []);
  renderWorkspaceMutations();
  renderBuildAvailability();

  const terminal = ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(productStatus)
    || ["failed", "stopped", "interrupted"].includes(String(display.status || "").toLowerCase());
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
  if (["rejected", "invalid", "failed"].includes(status)) return "rejected";
  if (["interrupted", "stopped"].includes(status)) return "warn";
  return "neutral";
}

function renderProduct(status, productStatus) {
  const run = durableActiveRun() || {};
  const product = status.product || run.product || {};
  const banner = $("productBanner");
  const descriptions = {
    accepted: ["Validated map", "Accepted", "Orthomosaic and DSM passed product, georeference, and QA checks."],
    accepted_with_override: ["Validated with operator decision", "Accepted with override", "A measured QA exception was explicitly accepted and remains attached to this delivery."],
    rejected: ["QA rejection", "Candidate rejected", "The candidate is retained as evidence but is not published as a map product."],
    unreferenced: ["Reference contract not met", "Unreferenced candidate", "Raster geometry exists, but no UTM-georeferenced deliverable is published."],
    invalid: ["Structural product failure", "Invalid candidate", "A required orthomosaic or DSM is missing, corrupt, incompatible, or spatially inconsistent."],
    failed: ["Build stopped before product validation", "Build failed", status.message || run.message || "Review the preserved engine evidence, then start a fresh Retry."],
    interrupted: ["Retry available", "Build interrupted", "The server stopped during processing. Logs and run evidence remain preserved."],
    stopped: ["Evidence retained", "Build stopped", "No candidate was published. Retry starts a fresh build and keeps this run intact."]
  };
  const normalized = descriptions[productStatus] ? productStatus : descriptions[String(status.status || "").toLowerCase()] ? String(status.status).toLowerCase() : "failed";
  const [kicker, title, message] = descriptions[normalized];
  banner.className = `productBanner ${productTone(normalized)}`;
  banner.querySelector("use").setAttribute("href", `#i-${normalized === "accepted" || normalized === "accepted_with_override" ? "check" : normalized === "interrupted" || normalized === "stopped" ? "history" : "alert"}`);
  $("productKicker").textContent = kicker;
  $("resultsTitle").textContent = title;
  $("productMessage").textContent = message;
  const badgeStatus = productStatus !== "not_published" ? productStatus : normalized;
  setBadge($("productStateBadge"), humanize(badgeStatus), productTone(badgeStatus));
  renderQa(product, run, status);
  renderArtifacts(run, status, product);
  const resumable = ["rejected", "unreferenced", "invalid", "failed", "interrupted", "stopped"].includes(normalized);
  $("retryButton").hidden = !resumable;
  $("retryButton").disabled = isBuildRunning();
  $("retryButton").title = isBuildRunning() ? "Stop the active build before starting a Retry" : "Start a fresh build and preserve this run";
  $("retryButton").dataset.runId = run.run_id || status.job_id || "";
  const productRunId = run.run_id || status.job_id || "";
  renderBaselineButton(productRunId, ["accepted", "accepted_with_override"].includes(productStatus));
  $("exportPackageButton").querySelector("span").textContent = ["accepted", "accepted_with_override"].includes(productStatus) ? "Export Package" : "Export debug package";
  if (productRunId && !state.baselineByRun.has(productRunId)) refreshBaselineStatus(productRunId).catch(() => {});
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
  const orderedKeys = Object.keys(qaLabels).filter((key) => metrics[key] !== undefined);
  const qaMarkup = orderedKeys.slice(0, 9).map((key) => {
    let tone = "";
    const value = Number(metrics[key]);
    if (key.includes("coverage") || key.includes("fraction") || key === "registration_ratio") tone = value >= .95 ? "ok" : value >= .8 ? "warn" : "bad";
    if (key === "local_displacement_p90_m") tone = value <= .25 ? "ok" : value <= .75 ? "warn" : "bad";
    return metricCard(qaLabels[key], formatMetric(key, metrics[key]), tone);
  }).join("");
  $("qaMetrics").innerHTML = productFacts.join("") + (qaMarkup || metricCard("QA evidence", qa.status ? humanize(qa.status) : "No complete metric set", qa.status === "passed" ? "ok" : "warn"));
  $("qaState").textContent = qa.status ? humanize(qa.status) : "Contract incomplete";

  const failures = mergeFailures(qa.failures || [], status.qa_failures || [], run.overrideable_failures || status.overrideable_failures || []);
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
    return `<div class="failureItem ${canOverride ? "" : "structural"}">${icon(overridden ? "check" : "alert")}<div><strong>${escapeHtml(failure.message || humanize(failure.code || "quality exception"))}</strong><span>${escapeHtml(overridden ? "Accepted by an explicit operator decision." : canOverride ? hasRetainedCandidate ? "A complete candidate exists in quarantine. Promotion publishes it only after this measured exception is acknowledged." : "No complete product exists yet. A Retry can record this QA exception before starting a new run." : "Structural product requirement. This cannot be relabeled as accepted.")}</span></div>${canOverride ? `<button class="secondaryButton qaOverrideButton" type="button" data-code="${escapeHtml(failure.code)}" data-mode="${mode}"${retryBlocked ? ' disabled title="Stop the active build before starting a Retry"' : ""}>${hasRetainedCandidate ? "Review candidate promotion" : "Retry with exception"}</button>` : ""}</div>`;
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
    if (artifact && artifact.path) productPaths.set(String(artifact.path), kind);
  });
  const priority = { ortho: 0, dsm: 1, preview: 2, contract: 3, report: 4, evidence: 5 };
  const productStatus = effectiveProductStatus(status);
  const publishable = ["accepted", "accepted_with_override"].includes(productStatus);
  const artifacts = records.map((record) => {
    const lower = String(record.name || "").toLowerCase();
    let kind = productPaths.get(String(record.path || "")) || "evidence";
    if (/preview\.(png|jpg|jpeg)$/.test(lower)) kind = "preview";
    else if (lower.includes("product_contract")) kind = "contract";
    else if (lower.endsWith(".tif") && lower.includes("ortho")) kind = "ortho";
    else if (lower.endsWith(".tif") && (lower.includes("dsm") || lower.includes("z_num"))) kind = "dsm";
    else if ([".json", ".html", ".md", ".pdf"].some((suffix) => lower.endsWith(suffix))) kind = "report";
    return { ...record, kind };
  }).sort((a, b) => (priority[a.kind] ?? 9) - (priority[b.kind] ?? 9));
  $("artifactTitle").textContent = publishable ? "Delivery files" : "Debug evidence";
  $("artifactSummary").textContent = `${artifacts.length} registered file${artifacts.length === 1 ? "" : "s"}`;
  $("artifactList").innerHTML = artifacts.slice(0, 18).map((artifact) => {
    const deliveryLabel = { ortho: "Orthomosaic", dsm: "DSM", preview: "Map preview", contract: "Product contract", report: "QA report", evidence: artifact.name }[artifact.kind];
    const debugLabel = { ortho: "Unpublished orthomosaic candidate", dsm: "Unpublished DSM candidate", preview: "Candidate preview evidence", contract: "Candidate contract", report: "QA evidence", evidence: artifact.name }[artifact.kind];
    const label = publishable ? deliveryLabel : debugLabel;
    return `<a class="artifactLink${publishable ? "" : " debugArtifact"}" href="/api/map/artifact?id=${encodeURIComponent(artifact.artifact_id)}" ${artifact.kind === "preview" ? 'target="_blank" rel="noopener"' : `download="${escapeHtml(artifact.name || "dronesuit-artifact")}"`}>${icon(artifact.kind === "preview" ? "image" : artifact.kind === "ortho" || artifact.kind === "dsm" ? "map" : "package")}<span><strong>${escapeHtml(label || artifact.name || "Run evidence")}</strong><span>${escapeHtml(artifact.name || "Registered artifact")} - ${escapeHtml(formatBytes(artifact.size_bytes))}</span></span>${icon("download")}</a>`;
  }).join("") || `<div class="inlineNotice">Registered artifact links appear after the run manifest is persisted.</div>`;
  const preview = artifacts.find((artifact) => artifact.kind === "preview");
  $("mapPreview").innerHTML = preview && publishable
    ? `<img src="/api/map/artifact?id=${encodeURIComponent(preview.artifact_id)}" alt="Orthomosaic preview for this run" />`
    : `<div class="previewPlaceholder">${icon("map")}<strong>${publishable ? "Map preview" : "No published map"}</strong><span>${publishable ? "A delivery preview was not registered." : "Candidate rasters remain labeled as debug evidence until accepted."}</span></div>`;
}

async function refreshMapStatus() {
  if (state.busy.has("status")) return;
  state.busy.add("status");
  try {
    const status = await api("/api/map/status");
    const previousTerminal = state.map && !state.map.running && effectiveProductStatus(state.map);
    state.liveMap = status;
    if (!state.selectedRunId || state.selectedRunId === status.job_id) state.map = status;
    state.pollSequence += 1;
    if (status.running || state.pollSequence % 3 === 0 || status.product_status !== "not_published") await refreshDurableState();
    renderMapStatus(status);
    const nowTerminal = !status.running && effectiveProductStatus(status);
    if (previousTerminal !== nowTerminal && ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(nowTerminal)) {
      toast(nowTerminal === "accepted" ? "Map accepted" : "Map build finished", productStateMessage(nowTerminal), nowTerminal === "accepted" ? "success" : "warning", 8000);
    }
    setConnection("online", "Local session");
  } catch (error) {
    setConnection("offline", "Connection lost");
  } finally {
    state.busy.delete("status");
    scheduleMapPoll(isBuildRunning() ? 1400 : 12000);
  }
}

function productStateMessage(productStatus) {
  return {
    accepted: "Orthomosaic, DSM, UTM reference, and QA checks passed.",
    accepted_with_override: "The product is accepted with a recorded QA exception.",
    rejected: "The candidate did not pass QA and was not published.",
    unreferenced: "No UTM map product was published.",
    invalid: "A structural product check failed."
  }[productStatus] || "Run evidence is ready.";
}

function scheduleMapPoll(delay) {
  window.clearTimeout(state.pollTimer);
  state.pollTimer = window.setTimeout(refreshMapStatus, delay);
}

async function refreshDurableState() {
  const [projectResponse, runsResponse] = await Promise.all([api("/api/projects/current"), api("/api/runs/history")]);
  hydrateProject(projectResponse.project);
  state.runs = runsResponse.runs || [];
  renderProject();
  renderRunHistory();
}

function startEventStream() {
  if (!("EventSource" in window)) return;
  if (state.eventSource) state.eventSource.close();
  const source = new EventSource("/api/events");
  state.eventSource = source;
  source.addEventListener("snapshot", (event) => {
    try {
      const snapshot = JSON.parse(event.data);
      if (snapshot.project) hydrateProject(snapshot.project);
      if (snapshot.map) {
        state.liveMap = snapshot.map;
        if (!state.selectedRunId || state.selectedRunId === snapshot.map.job_id) state.map = snapshot.map;
        renderMapStatus(snapshot.map);
      }
      if (snapshot.dependencies) {
        hydrateDependencies(snapshot.dependencies);
        renderDependencies();
      }
      renderProject();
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
  $("qaOverrideMessage").textContent = failure && failure.message ? failure.message : humanize(code);
  $("qaOverrideTitle").textContent = mode === "retry" ? "Retry with QA exception" : "Promote retained candidate";
  $("qaOverrideSubmit").textContent = mode === "retry" ? "Record exception and retry" : "Promote with exception";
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
      include_rejected_debug: $("includeRejectedDebug").checked
    }, { responseType: "blob", filename: "dronesuit-delivery.zip" });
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
    const result = await api("/api/flight/export?package=kmz", payload, { responseType: "blob", filename: "dronesuit-mission.kmz" });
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
  target.postMessage({ type: "dronesuit:planner-visibility", visible }, window.location.origin);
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
    const result = await api("/api/capture/retake-export", { retake_payload: state.capture.retake_payload, package: "kmz" }, { responseType: "blob", filename: "dronesuit-retake.kmz" });
    downloadBlob(result);
    toast("Retake mission ready", result.filename, "success");
  } catch (error) {
    toast("Retake export failed", error.message, "error", 0);
  }
}

async function discoverWaypoint() {
  try {
    const response = await api("/api/waypoint/discover", { query: $("waypointRoot").value.trim() || undefined });
    const candidates = response.locations || response.roots || response.candidates || [];
    const path = (candidates[0] && (candidates[0].path || candidates[0])) || response.path;
    if (path) {
      invalidateDjiPreview();
      $("waypointRoot").value = path;
      renderDjiAvailability();
      toast("Waypoint folder found", shortPath(path), "success");
    } else {
      toast("No waypoint folder found", "Browse a mounted device or paste its server-visible path.", "warning");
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
  const recovery = $("recoveryNotice");
  recovery.hidden = interrupted.length === 0;
  if (interrupted.length) {
    recovery.className = "inlineNotice warning";
    recovery.textContent = `${interrupted.length} interrupted run${interrupted.length === 1 ? " has" : "s have"} preserved evidence. Retry starts a fresh run.`;
  }
  $("runHistory").innerHTML = runs.map((run) => {
    const status = run.product_status && run.product_status !== "not_published" ? run.product_status : run.status || "unknown";
    const tone = productTone(status);
    const resumable = ["interrupted", "stopped", "failed", "rejected", "unreferenced", "invalid"].includes(status);
    const canExport = ["accepted", "accepted_with_override"].includes(status);
    return `<article class="runRecord ${escapeHtml(tone)}"><div class="runStateIcon">${icon(canExport ? "check" : status === "interrupted" ? "history" : "alert")}</div><div class="runPrimary"><strong>${escapeHtml(shortPath(run.photos_dir) || run.run_id)}</strong><span>${escapeHtml(run.message || humanize(status))}</span></div><div class="runDatum"><span>State</span><strong>${escapeHtml(humanize(status))}</strong></div><div class="runDatum"><span>Engine</span><strong>${escapeHtml(humanize(run.engine))}</strong></div><div class="runDatum"><span>Started</span><strong>${escapeHtml(formatDate(run.started_at))}</strong></div><div class="runActions"><button class="iconButton viewRunButton" type="button" data-run-id="${escapeHtml(run.run_id)}" title="Open run" aria-label="Open run">${icon("external")}</button>${resumable ? `<button class="secondaryButton retryRunButton" type="button" data-run-id="${escapeHtml(run.run_id)}"${isBuildRunning() ? ' disabled title="Stop the active build before starting a Retry"' : ""}>Retry</button>` : ""}</div></article>`;
  }).join("") || `<div class="emptyState">${icon("history")}<strong>No builds yet</strong><span>Your first inspected photo set will appear here when its build starts.</span></div>`;
  $$(".viewRunButton", $("runHistory")).forEach((button) => button.addEventListener("click", () => openHistoricalRun(button.dataset.runId)));
  $$(".retryRunButton", $("runHistory")).forEach((button) => button.addEventListener("click", () => retryRun(button.dataset.runId)));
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
    product_status: run.product_status,
    product: run.product,
    message: run.message,
    progress: run.progress || { percent: ["accepted", "accepted_with_override", "rejected", "unreferenced", "invalid"].includes(run.product_status) ? 100 : 0 },
    qa_failures: run.qa_failures || [],
    overrideable_failures: run.overrideable_failures || []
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

function openExpertControls() {
  const suggestion = state.suggestion || {};
  $$('[data-enable-override]').forEach((toggle) => {
    const key = toggle.dataset.enableOverride;
    const control = document.querySelector(`[data-override-control="${key}"]`);
    const enabled = Object.prototype.hasOwnProperty.call(state.overrides, key);
    toggle.checked = enabled;
    control.disabled = !enabled;
    toggle.closest(".overrideField").classList.toggle("enabled", enabled);
    const value = enabled ? state.overrides[key] : suggestion[key];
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
    hint.textContent = suggestedValue === undefined || suggestedValue === null || suggestedValue === "" ? "Automatic: hardware default" : `Automatic: ${humanize(String(suggestedValue))}`;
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
    if (key === "min_registration_ratio" && Number(control.value) < Number(suggestion.min_registration_ratio || .8)) risky = true;
  });
  $("expertRisk").hidden = enabledCount === 0;
  $("expertDialog").dataset.risky = risky ? "true" : "false";
  $("expertDialog").dataset.overrideCount = String(enabledCount);
  $("expertIntro").textContent = enabledCount ? `${enabledCount} automatic value${enabledCount === 1 ? " is" : "s are"} being replaced.` : "Automatic settings are active. Enable only values you want to replace.";
  $("applyExpertButton").textContent = enabledCount ? `Apply ${enabledCount} override${enabledCount === 1 ? "" : "s"}` : "Use automatic plan";
  $("expertAckTitle").textContent = risky ? "I understand these values can produce an unpublishable or lower-confidence candidate." : "I am choosing these values instead of the automatic plan.";
  $("expertAckDetail").textContent = risky ? "The original recommendation, changed values, and reason remain in the run record." : "The automatic suggestion and this reason remain in the run record.";
}

function readOverrideValue(key, control) {
  if (["max_threads"].includes(key)) return Number(control.value);
  if (["min_registration_ratio"].includes(key)) return Number(control.value);
  if (["require_utm", "generate_3d_surface"].includes(key)) return control.value === "true";
  return control.value;
}

async function applyExpertControls(event) {
  event.preventDefault();
  const overrides = {};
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
  if (effective.georef_mode === "gcp" && (!effective.gcp_def || !effective.gcp_meas)) {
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
  const hasOverrides = Object.keys(overrides).length > 0;
  const reason = $("expertReason").value.trim();
  if (hasOverrides && (!$("expertRiskCheck").checked || reason.length < 8)) {
    toast("Explicit acknowledgement required", `Confirm ${risky ? "the consequence" : "the choice"} and record the operational reason.`, "warning");
    return;
  }
  const preservedAcknowledgements = state.acknowledgements.filter((item) => item && !["expert_recommendation_override", "expert_risk_override"].includes(item.code));
  const acknowledgements = hasOverrides ? [...preservedAcknowledgements, {
    code: risky ? "expert_risk_override" : "expert_recommendation_override",
    confirmed: true,
    decision: risky ? "accepted-risk" : "override",
    reason,
    fields: Object.keys(overrides),
    recorded_at: new Date().toISOString()
  }] : preservedAcknowledgements;
  try {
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
    state.map = state.liveMap = sanitizeMapForProject(map, state.runs);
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
  $("storageOverrideButton").addEventListener("click", acknowledgeLowDiskAndBuild);
  $("stopBuildButton").addEventListener("click", stopBuild);
  $("retryButton").addEventListener("click", () => retryRun($("retryButton").dataset.runId));
  $("expertButton").addEventListener("click", openExpertControls);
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
  $("exportPackageButton").addEventListener("click", openExportDialog);
  $("exportForm").addEventListener("submit", exportPackage);
  $("newProjectButton").addEventListener("click", openProjectDialog);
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

bootstrap();
