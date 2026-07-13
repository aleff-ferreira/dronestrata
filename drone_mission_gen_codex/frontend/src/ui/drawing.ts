import maplibregl, { Map as MlMap, Marker } from "maplibre-gl";
import { bearingDeg, destination, haversineM, polygonSelfIntersects } from "../core/geo";
import type { MissionState, Point } from "../core/models";
import { simplify } from "./simplify";

export type DrawingTool = "polygon" | "line" | "poi" | "rectangle" | "circle" | "freehand";

export interface DrawingHost {
  state: MissionState;
  pushUndo(): void;
  recompute(): void;
  recomputeLight(): void;
  finishGeometry(): void;
  fitMission(): void;
}

interface DrawingContext {
  map: MlMap;
  host: DrawingHost;
}

interface VertexSelection {
  collection: "polygon" | "centerline" | "manual";
  index: number;
}

const FREEHAND_SIMPLIFY_M = 4;

export class DrawingEngine {
  private map: MlMap;
  private host: DrawingHost;
  private vertexMarkers: Marker[] = [];
  private midpointMarkers: Marker[] = [];
  private startEndMarkers: Marker[] = [];
  private batteryMarkers: Marker[] = [];
  private rotationMarker: Marker | null = null;
  private poiMarker: Marker | null = null;
  private rectangleAnchor: Point | null = null;
  private freehandActive = false;
  private freehandBuffer: Point[] = [];
  private selection: VertexSelection | null = null;

  constructor(ctx: DrawingContext) {
    this.map = ctx.map;
    this.host = ctx.host;
    this.map.on("mousemove", this.onPointerMove);
    this.map.on("mouseup", this.onPointerUp);
    this.map.getCanvas().addEventListener("pointerdown", this.onCanvasPointerDown);
  }

  destroy(): void {
    this.clearAllMarkers();
  }

  /** External API ------------------------------------------------------- */

  startTool(tool: DrawingTool): void {
    const s = this.host.state;
    this.host.pushUndo();
    this.selection = null;
    s.drawing = { kind: this.toDrawingKind(tool), finished: false };
    s.gridGenerated = false;
    if (tool === "polygon" || tool === "rectangle" || tool === "freehand") {
      s.polygon = [];
      s.missionType = s.missionType === "crosshatch_grid" || s.missionType === "oblique_scan" ? s.missionType : "polygon_grid";
    }
    if (tool === "line") {
      if (s.missionType === "corridor") s.centerline = [];
      else { s.missionType = "manual"; s.manualPoints = []; }
    }
    if (tool === "poi" || tool === "circle") {
      s.missionType = "poi_orbit";
      s.poi = null;
    }
    this.rectangleAnchor = null;
    this.freehandActive = false;
    this.freehandBuffer = [];
    this.host.recompute();
    this.setCursor(tool);
  }

  cancel(): void {
    this.host.state.drawing = { kind: null, finished: false };
    this.rectangleAnchor = null;
    this.freehandActive = false;
    this.freehandBuffer = [];
    this.setCursor("none");
    this.host.recompute();
  }

  finish(): void {
    const s = this.host.state;
    if (s.drawing.kind === "polygon" || s.drawing.kind === "rectangle" || s.drawing.kind === "freehand") {
      if (s.polygon.length < 3) return;
      s.drawing = { kind: null, finished: true };
      s.gridGenerated = true;
    } else if (s.drawing.kind === "line") {
      const pts = s.missionType === "corridor" ? s.centerline : s.manualPoints;
      if (pts.length < 2) return;
      s.drawing = { kind: null, finished: true };
      s.gridGenerated = true;
    } else if (s.drawing.kind === "poi" || s.drawing.kind === "circle") {
      if (!s.poi) return;
      s.drawing = { kind: null, finished: true };
      s.gridGenerated = true;
    }
    this.setCursor("none");
    this.host.finishGeometry();
  }

  handleMapClick(point: Point, mouseEvent: MouseEvent): boolean {
    const s = this.host.state;
    if (mouseEvent.detail >= 2) return true; // suppress click leg of dblclick
    if (!s.drawing.kind) return false;

    if (s.drawing.kind === "polygon") {
      this.host.pushUndo();
      s.polygon.push(point);
      s.drawing.finished = false;
      s.gridGenerated = false;
      this.host.recompute();
      return true;
    }
    if (s.drawing.kind === "line") {
      this.host.pushUndo();
      if (s.missionType === "corridor") s.centerline.push(point);
      else s.manualPoints.push(point);
      s.drawing.finished = false;
      this.host.recompute();
      return true;
    }
    if (s.drawing.kind === "poi") {
      this.host.pushUndo();
      s.poi = point;
      s.drawing = { kind: null, finished: true };
      s.gridGenerated = true;
      this.host.finishGeometry();
      return true;
    }
    if (s.drawing.kind === "rectangle") {
      this.host.pushUndo();
      if (!this.rectangleAnchor) {
        this.rectangleAnchor = point;
        s.polygon = [point];
        this.host.recompute();
      } else {
        s.polygon = this.rectangleCorners(this.rectangleAnchor, point);
        this.rectangleAnchor = null;
        s.drawing = { kind: null, finished: true };
        s.gridGenerated = true;
        this.host.finishGeometry();
      }
      return true;
    }
    if (s.drawing.kind === "circle") {
      this.host.pushUndo();
      if (!s.poi) {
        s.poi = point;
        this.host.recompute();
      } else {
        const radius = haversineM(s.poi, point);
        s.settings.orbit_radius_m = Math.max(5, Math.round(radius));
        s.drawing = { kind: null, finished: true };
        s.gridGenerated = true;
        this.host.finishGeometry();
      }
      return true;
    }
    return false;
  }

  handleMapDoubleClick(): boolean {
    const s = this.host.state;
    if (!s.drawing.kind) return false;
    this.finish();
    return true;
  }

  /** Backspace removes the last vertex while drawing. */
  popLastVertex(): void {
    const s = this.host.state;
    if (!s.drawing.kind) return;
    this.host.pushUndo();
    if (s.drawing.kind === "polygon" || s.drawing.kind === "freehand" || s.drawing.kind === "rectangle") {
      s.polygon.pop();
    } else if (s.drawing.kind === "line") {
      if (s.missionType === "corridor") s.centerline.pop();
      else s.manualPoints.pop();
    }
    this.host.recompute();
  }

  /** Delete removes selected vertex (after drawing is finished). */
  deleteSelected(): boolean {
    if (!this.selection) return false;
    const points = this.collection(this.selection.collection);
    if (this.selection.collection === "polygon" && points.length <= 3) return false;
    this.host.pushUndo();
    points.splice(this.selection.index, 1);
    this.selection = null;
    this.host.state.gridGenerated = this.host.state.polygon.length >= 3;
    this.host.recompute();
    return true;
  }

  selectVertex(collection: "polygon" | "centerline" | "manual", index: number): void {
    this.selection = { collection, index };
    this.host.recomputeLight();
  }

  clearSelection(): void {
    if (!this.selection) return;
    this.selection = null;
    this.host.recomputeLight();
  }

  /** Re-render all the on-map handles. Called after every state change. */
  rebuildMarkers(mission: { waypoints: { point: Point }[]; stats: { battery_segments: number } | null }): void {
    this.clearAllMarkers();

    const colName = this.activeCollection();
    if (colName) this.buildVertexHandles(colName);
    if (this.host.state.poi) this.buildPoiHandle();

    if (this.host.state.gridGenerated && mission.waypoints.length > 1) {
      this.buildStartEndMarkers(mission.waypoints[0].point, mission.waypoints[mission.waypoints.length - 1].point);
      const segments = mission.stats?.battery_segments ?? 1;
      if (segments > 1) {
        const perSeg = Math.ceil(mission.waypoints.length / segments);
        for (let s = 1; s < segments; s += 1) {
          const idx = Math.min(mission.waypoints.length - 1, perSeg * s);
          this.buildBatteryMarker(mission.waypoints[idx].point, s);
        }
      }
    }

    if (
      this.host.state.gridGenerated &&
      this.host.state.polygon.length >= 3 &&
      this.host.state.missionType !== "corridor" &&
      this.host.state.missionType !== "poi_orbit"
    ) {
      this.buildRotationHandle();
    }
  }

  /** Internal helpers --------------------------------------------------- */

  private toDrawingKind(tool: DrawingTool): MissionState["drawing"]["kind"] {
    if (tool === "polygon" || tool === "rectangle" || tool === "freehand") {
      // store fine-grained kind so click handler dispatches correctly
      return tool;
    }
    if (tool === "line") return "line";
    if (tool === "poi" || tool === "circle") return tool;
    return null;
  }

  private setCursor(tool: DrawingTool | "none"): void {
    const canvas = this.map.getCanvas();
    if (tool === "none") { canvas.style.cursor = ""; return; }
    canvas.style.cursor = tool === "freehand" ? "crosshair" : "crosshair";
  }

  private rectangleCorners(a: Point, b: Point): Point[] {
    return [
      { lat: a.lat, lon: a.lon, alt_m: a.alt_m },
      { lat: a.lat, lon: b.lon, alt_m: a.alt_m },
      { lat: b.lat, lon: b.lon, alt_m: a.alt_m },
      { lat: b.lat, lon: a.lon, alt_m: a.alt_m }
    ];
  }

  private activeCollection(): "polygon" | "centerline" | "manual" | null {
    const s = this.host.state;
    if (s.polygon.length) return "polygon";
    if (s.centerline.length) return "centerline";
    if (s.manualPoints.length) return "manual";
    return null;
  }

  private collection(name: "polygon" | "centerline" | "manual"): Point[] {
    const s = this.host.state;
    if (name === "polygon") return s.polygon;
    if (name === "centerline") return s.centerline;
    return s.manualPoints;
  }

  private clearAllMarkers(): void {
    [this.vertexMarkers, this.midpointMarkers, this.startEndMarkers, this.batteryMarkers].forEach((arr) => {
      arr.forEach((m) => m.remove());
      arr.length = 0;
    });
    if (this.rotationMarker) { this.rotationMarker.remove(); this.rotationMarker = null; }
    if (this.poiMarker) { this.poiMarker.remove(); this.poiMarker = null; }
  }

  private buildVertexHandles(name: "polygon" | "centerline" | "manual"): void {
    const points = this.collection(name);
    const drawing = this.host.state.drawing.kind !== null;
    const isPolygonClosed = name === "polygon" && !drawing && points.length >= 3;
    const invalid = name === "polygon" && polygonSelfIntersects(points);

    points.forEach((point, index) => {
      const el = document.createElement("div");
      const isSelected = this.selection?.collection === name && this.selection.index === index;
      el.className = `vertexHandle${invalid ? " invalid" : ""}${isSelected ? " selected" : ""}`;
      el.title = "Drag to move • click to select • Delete to remove";
      el.tabIndex = 0;
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.selectVertex(name, index);
      });
      el.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        if (name === "polygon" && points.length <= 3) return;
        this.host.pushUndo();
        points.splice(index, 1);
        if (name === "polygon" && points.length < 3) this.host.state.gridGenerated = false;
        this.selection = null;
        this.host.recompute();
      });
      const marker = new maplibregl.Marker({ element: el, draggable: true, anchor: "center" })
        .setLngLat([point.lon, point.lat])
        .addTo(this.map);
      marker.on("dragstart", () => { this.host.pushUndo(); this.selection = { collection: name, index }; });
      marker.on("drag", () => {
        const ll = marker.getLngLat();
        points[index] = { lat: ll.lat, lon: ll.lng, alt_m: this.host.state.settings.altitude_m };
        this.host.recomputeLight();
      });
      marker.on("dragend", () => this.host.recompute());
      this.vertexMarkers.push(marker);
    });

    if (!drawing && points.length >= 2) {
      const totalEdges = isPolygonClosed ? points.length : points.length - 1;
      for (let i = 0; i < totalEdges; i += 1) {
        const a = points[i];
        const b = points[(i + 1) % points.length];
        const mid: Point = { lat: (a.lat + b.lat) / 2, lon: (a.lon + b.lon) / 2 };
        const el = document.createElement("div");
        el.className = "vertexHandle midpoint";
        el.title = "Drag to insert a corner here";
        const marker = new maplibregl.Marker({ element: el, draggable: true, anchor: "center" })
          .setLngLat([mid.lon, mid.lat])
          .addTo(this.map);
        let inserted = false;
        marker.on("dragstart", () => {
          this.host.pushUndo();
          inserted = true;
          points.splice(i + 1, 0, { ...mid, alt_m: this.host.state.settings.altitude_m });
        });
        marker.on("drag", () => {
          if (!inserted) return;
          const ll = marker.getLngLat();
          points[i + 1] = { lat: ll.lat, lon: ll.lng, alt_m: this.host.state.settings.altitude_m };
          this.host.recomputeLight();
        });
        marker.on("dragend", () => this.host.recompute());
        this.midpointMarkers.push(marker);
      }
    }
  }

  private buildPoiHandle(): void {
    const s = this.host.state;
    if (!s.poi) return;
    const el = document.createElement("div");
    el.className = "vertexHandle poi";
    el.title = "Drag to move POI";
    const marker = new maplibregl.Marker({ element: el, draggable: true, anchor: "center" })
      .setLngLat([s.poi.lon, s.poi.lat])
      .addTo(this.map);
    marker.on("dragstart", () => this.host.pushUndo());
    marker.on("drag", () => {
      const ll = marker.getLngLat();
      s.poi = { lat: ll.lat, lon: ll.lng, alt_m: s.settings.altitude_m };
      this.host.recomputeLight();
    });
    marker.on("dragend", () => this.host.recompute());
    this.poiMarker = marker;
  }

  private buildStartEndMarkers(start: Point, end: Point): void {
    const startEl = document.createElement("div");
    startEl.className = "startEndMarker";
    startEl.textContent = "Start";
    this.startEndMarkers.push(new maplibregl.Marker({ element: startEl, anchor: "bottom" }).setLngLat([start.lon, start.lat]).addTo(this.map));
    const endEl = document.createElement("div");
    endEl.className = "startEndMarker end";
    endEl.textContent = "End";
    this.startEndMarkers.push(new maplibregl.Marker({ element: endEl, anchor: "bottom" }).setLngLat([end.lon, end.lat]).addTo(this.map));
  }

  private buildBatteryMarker(p: Point, index: number): void {
    const el = document.createElement("div");
    el.className = "startEndMarker battery";
    el.textContent = `Swap ${index}`;
    this.batteryMarkers.push(new maplibregl.Marker({ element: el, anchor: "bottom" }).setLngLat([p.lon, p.lat]).addTo(this.map));
  }

  private polygonCentroid(points: Point[]): Point {
    const lat = points.reduce((s, p) => s + p.lat, 0) / points.length;
    const lon = points.reduce((s, p) => s + p.lon, 0) / points.length;
    return { lat, lon };
  }

  private polygonExtentM(points: Point[]): number {
    if (points.length < 2) return 100;
    const c = this.polygonCentroid(points);
    let max = 0;
    for (const p of points) { const d = haversineM(c, p); if (d > max) max = d; }
    return max;
  }

  private buildRotationHandle(): void {
    const s = this.host.state;
    if (s.polygon.length < 3) return;
    const c = this.polygonCentroid(s.polygon);
    const radius = this.polygonExtentM(s.polygon) * 1.4 + 30;
    const handlePoint = destination(c, s.settings.grid_angle_deg, radius);
    const el = document.createElement("div");
    el.className = "rotationHandle";
    el.textContent = "↻";
    el.title = "Drag to rotate the flight grid";
    const marker = new maplibregl.Marker({ element: el, draggable: true, anchor: "center" })
      .setLngLat([handlePoint.lon, handlePoint.lat])
      .addTo(this.map);
    let started = false;
    marker.on("dragstart", () => { started = true; this.host.pushUndo(); });
    marker.on("drag", () => {
      if (!started) return;
      const ll = marker.getLngLat();
      const angle = bearingDeg(c, { lat: ll.lat, lon: ll.lng });
      s.settings.grid_angle_deg = Math.round(angle);
      this.host.recomputeLight();
      const renormalized = destination(c, s.settings.grid_angle_deg, radius);
      marker.setLngLat([renormalized.lon, renormalized.lat]);
    });
    marker.on("dragend", () => this.host.recompute());
    this.rotationMarker = marker;
  }

  /** Freehand drag handlers -------------------------------------------- */

  private onCanvasPointerDown = (e: PointerEvent): void => {
    if (this.host.state.drawing.kind !== "freehand") return;
    if (e.button !== 0) return;
    this.freehandActive = true;
    this.freehandBuffer = [];
    this.map.dragPan.disable();
    this.host.pushUndo();
    this.host.state.polygon = [];
  };

  private onPointerMove = (e: maplibregl.MapMouseEvent): void => {
    if (!this.freehandActive) return;
    const p: Point = { lat: e.lngLat.lat, lon: e.lngLat.lng, alt_m: this.host.state.settings.altitude_m };
    const last = this.freehandBuffer[this.freehandBuffer.length - 1];
    if (!last || haversineM(last, p) > FREEHAND_SIMPLIFY_M / 4) {
      this.freehandBuffer.push(p);
      this.host.state.polygon = simplify(this.freehandBuffer, FREEHAND_SIMPLIFY_M);
      this.host.recomputeLight();
    }
  };

  private onPointerUp = (): void => {
    if (!this.freehandActive) return;
    this.freehandActive = false;
    this.map.dragPan.enable();
    if (this.host.state.polygon.length >= 3) {
      this.host.state.drawing = { kind: null, finished: true };
      this.host.state.gridGenerated = true;
      this.host.finishGeometry();
    } else {
      this.host.recompute();
    }
  };
}

// `simplify` lives in ./simplify so it can be unit-tested without pulling
// MapLibre into a JSDOM environment.
export { simplify };
