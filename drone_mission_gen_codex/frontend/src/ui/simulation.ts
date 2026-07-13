import maplibregl, { Marker } from "maplibre-gl";
import { bearingDeg, haversineM } from "../core/geo";
import type { MissionPlan, Point } from "../core/models";

interface SimSegment {
  from: Point;
  to: Point;
  distance: number;
  bearing: number;
  fromIndex: number;
}

export interface SimulationStatus {
  running: boolean;
  paused: boolean;
  elapsedSec: number;
  totalSec: number;
  distance: number;
  totalDistance: number;
  imagesCaptured: number;
  totalImages: number;
  battery: number;
  segmentIndex: number;
}

type Listener = (status: SimulationStatus) => void;

export class MissionSimulator {
  private map: maplibregl.Map;
  private mission: MissionPlan;
  private segments: SimSegment[] = [];
  private speedMultiplier = 12;
  private elapsed = 0;
  private cumulativeDistance = 0;
  private totalDistance = 0;
  private totalDuration = 0;
  private animationId: number | null = null;
  private lastTimestamp = 0;
  private droneMarker: Marker | null = null;
  private droneEl: HTMLDivElement | null = null;
  private listener: Listener | null = null;
  private capturedImages = 0;
  private nextCaptureDistance = 0;
  private captureSpacing: number;
  paused = false;

  constructor(map: maplibregl.Map, mission: MissionPlan) {
    this.map = map;
    this.mission = mission;
    this.captureSpacing = Math.max(2, mission.stats?.trigger_spacing_m ?? 8);
    this.buildSegments();
    this.totalDistance = this.segments.reduce((s, seg) => s + seg.distance, 0);
    const speed = Math.max(0.5, mission.settings.speed_mps);
    this.totalDuration = this.totalDistance / speed;
  }

  private buildSegments(): void {
    const wps = this.mission.waypoints;
    for (let i = 1; i < wps.length; i += 1) {
      const from = wps[i - 1].point;
      const to = wps[i].point;
      const d = haversineM(from, to);
      if (d < 0.01) continue;
      this.segments.push({
        from,
        to,
        distance: d,
        bearing: bearingDeg(from, to),
        fromIndex: i - 1
      });
    }
  }

  setSpeedMultiplier(mult: number): void {
    this.speedMultiplier = Math.max(1, mult);
  }

  onUpdate(listener: Listener): void {
    this.listener = listener;
  }

  start(): void {
    if (this.animationId !== null) return;
    if (!this.segments.length) return;
    this.lastTimestamp = performance.now();
    if (!this.droneMarker) this.attachMarker(this.segments[0].from);
    this.paused = false;
    this.tick();
  }

  pause(): void {
    this.paused = true;
    if (this.animationId !== null) cancelAnimationFrame(this.animationId);
    this.animationId = null;
    this.emit();
  }

  resume(): void {
    if (this.paused) {
      this.paused = false;
      this.lastTimestamp = performance.now();
      this.tick();
    }
  }

  reset(): void {
    if (this.animationId !== null) cancelAnimationFrame(this.animationId);
    this.animationId = null;
    this.elapsed = 0;
    this.cumulativeDistance = 0;
    this.capturedImages = 0;
    this.nextCaptureDistance = 0;
    this.paused = false;
    if (this.segments.length) this.attachMarker(this.segments[0].from);
    this.emit();
  }

  destroy(): void {
    if (this.animationId !== null) cancelAnimationFrame(this.animationId);
    this.animationId = null;
    if (this.droneMarker) {
      this.droneMarker.remove();
      this.droneMarker = null;
    }
  }

  private attachMarker(point: Point): void {
    if (!this.droneEl) {
      this.droneEl = document.createElement("div");
      this.droneEl.className = "droneMarker";
      this.droneEl.textContent = "▲";
    }
    if (!this.droneMarker) {
      this.droneMarker = new maplibregl.Marker({ element: this.droneEl, anchor: "center" });
      this.droneMarker.setLngLat([point.lon, point.lat]).addTo(this.map);
    } else {
      this.droneMarker.setLngLat([point.lon, point.lat]);
    }
  }

  private updateMarker(point: Point, bearing: number, capturing: boolean): void {
    if (!this.droneMarker || !this.droneEl) return;
    this.droneMarker.setLngLat([point.lon, point.lat]);
    this.droneEl.style.transform = `rotate(${bearing}deg)`;
    this.droneEl.classList.toggle("flash", capturing);
  }

  private tick = (): void => {
    if (this.paused) return;
    const now = performance.now();
    const dtSec = ((now - this.lastTimestamp) / 1000) * this.speedMultiplier;
    this.lastTimestamp = now;
    this.elapsed += dtSec;
    const speed = Math.max(0.5, this.mission.settings.speed_mps);
    this.cumulativeDistance = Math.min(this.totalDistance, this.cumulativeDistance + dtSec * speed);

    const { point, bearing, segmentIndex } = this.locate(this.cumulativeDistance);
    let captured = false;
    while (this.cumulativeDistance >= this.nextCaptureDistance && this.nextCaptureDistance <= this.totalDistance) {
      this.capturedImages += 1;
      this.nextCaptureDistance += this.captureSpacing;
      captured = true;
    }
    this.updateMarker(point, bearing, captured);
    this.emit(segmentIndex);

    if (this.cumulativeDistance >= this.totalDistance) {
      if (this.animationId !== null) cancelAnimationFrame(this.animationId);
      this.animationId = null;
      return;
    }
    this.animationId = requestAnimationFrame(this.tick);
  };

  private locate(distance: number): { point: Point; bearing: number; segmentIndex: number } {
    let remaining = distance;
    for (let i = 0; i < this.segments.length; i += 1) {
      const seg = this.segments[i];
      if (remaining <= seg.distance) {
        const t = seg.distance === 0 ? 1 : remaining / seg.distance;
        return {
          point: {
            lat: seg.from.lat + (seg.to.lat - seg.from.lat) * t,
            lon: seg.from.lon + (seg.to.lon - seg.from.lon) * t
          },
          bearing: seg.bearing,
          segmentIndex: i
        };
      }
      remaining -= seg.distance;
    }
    const last = this.segments[this.segments.length - 1];
    return { point: last.to, bearing: last.bearing, segmentIndex: this.segments.length - 1 };
  }

  private emit(segmentIndex = 0): void {
    if (!this.listener) return;
    const reservePct = this.mission.stats?.battery_margin_percent ?? 30;
    const usableSec = Math.max(60, this.totalDuration);
    const battery = Math.max(0, 100 - (this.elapsed / usableSec) * (100 - Math.max(20, 100 - reservePct)));
    this.listener({
      running: this.animationId !== null && !this.paused,
      paused: this.paused,
      elapsedSec: this.elapsed,
      totalSec: this.totalDuration,
      distance: this.cumulativeDistance,
      totalDistance: this.totalDistance,
      imagesCaptured: this.capturedImages,
      totalImages: this.mission.stats?.estimated_image_count ?? 0,
      battery,
      segmentIndex
    });
  }
}
