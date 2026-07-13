import type { Point } from "./models";

const EARTH_RADIUS_M = 6371008.8;

interface XY {
  x: number;
  y: number;
}

function origin(points: Point[]): Point {
  if (!points.length) return { lat: 0, lon: 0 };
  return {
    lat: points.reduce((sum, p) => sum + p.lat, 0) / points.length,
    lon: points.reduce((sum, p) => sum + p.lon, 0) / points.length
  };
}

export function project(point: Point, base: Point): XY {
  const lat0 = (base.lat * Math.PI) / 180;
  return {
    x: ((point.lon - base.lon) * Math.PI / 180) * EARTH_RADIUS_M * Math.cos(lat0),
    y: ((point.lat - base.lat) * Math.PI / 180) * EARTH_RADIUS_M
  };
}

export function unproject(point: XY, base: Point, alt_m?: number): Point {
  return {
    lat: base.lat + (point.y / EARTH_RADIUS_M) * 180 / Math.PI,
    lon: base.lon + (point.x / (EARTH_RADIUS_M * Math.cos(base.lat * Math.PI / 180))) * 180 / Math.PI,
    alt_m
  };
}

function rotate(point: XY, angleDeg: number): XY {
  const angle = (angleDeg * Math.PI) / 180;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return { x: point.x * c - point.y * s, y: point.x * s + point.y * c };
}

export function haversineM(a: Point, b: Point): number {
  const lat1 = (a.lat * Math.PI) / 180;
  const lat2 = (b.lat * Math.PI) / 180;
  const dLat = lat2 - lat1;
  const dLon = ((b.lon - a.lon) * Math.PI) / 180;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)));
}

export function pathDistanceM(points: Point[]): number {
  let distance = 0;
  for (let i = 1; i < points.length; i += 1) distance += haversineM(points[i - 1], points[i]);
  return distance;
}

export function polygonAreaM2(points: Point[]): number {
  if (points.length < 3) return 0;
  const base = origin(points);
  const xy = points.map((p) => project(p, base));
  let area = 0;
  for (let i = 0; i < xy.length; i += 1) {
    const a = xy[i];
    const b = xy[(i + 1) % xy.length];
    area += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area) / 2;
}

function intersections(poly: XY[], y: number): number[] {
  const xs: number[] = [];
  for (let i = 0; i < poly.length; i += 1) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    if (a.y === b.y) continue;
    const low = Math.min(a.y, b.y);
    const high = Math.max(a.y, b.y);
    if (y < low || y >= high) continue;
    const t = (y - a.y) / (b.y - a.y);
    xs.push(a.x + t * (b.x - a.x));
  }
  return xs.sort((a, b) => a - b);
}

export function gridPathForPolygon(polygon: Point[], spacingM: number, altitudeM: number, angleDeg: number): Point[] {
  if (polygon.length < 3 || spacingM <= 0) return [];
  const base = origin(polygon);
  const rotated = polygon.map((p) => rotate(project(p, base), -angleDeg));
  const minY = Math.min(...rotated.map((p) => p.y));
  const maxY = Math.max(...rotated.map((p) => p.y));
  const rows: [XY, XY][] = [];
  for (let y = minY; y <= maxY + 1e-6; y += spacingM) {
    const xs = intersections(rotated, y);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      if (xs[i + 1] - xs[i] > 0.5) rows.push([{ x: xs[i], y }, { x: xs[i + 1], y }]);
    }
  }
  const path: Point[] = [];
  rows.forEach(([left, right], index) => {
    const ordered = index % 2 === 0 ? [left, right] : [right, left];
    ordered.forEach((p) => path.push(unproject(rotate(p, angleDeg), base, altitudeM)));
  });
  return path;
}

export function crosshatchPathForPolygon(polygon: Point[], spacingM: number, altitudeM: number, angleDeg: number): Point[] {
  return [
    ...gridPathForPolygon(polygon, spacingM, altitudeM, angleDeg),
    ...gridPathForPolygon(polygon, spacingM, altitudeM, angleDeg + 90)
  ];
}

export function bearingDeg(a: Point, b: Point): number {
  const lat1 = a.lat * Math.PI / 180;
  const lat2 = b.lat * Math.PI / 180;
  const dLon = (b.lon - a.lon) * Math.PI / 180;
  const y = Math.sin(dLon) * Math.cos(lat2);
  const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon);
  return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
}

export function destination(start: Point, bearing: number, distanceM: number, alt_m?: number): Point {
  const brng = bearing * Math.PI / 180;
  const lat1 = start.lat * Math.PI / 180;
  const lon1 = start.lon * Math.PI / 180;
  const angular = distanceM / EARTH_RADIUS_M;
  const lat2 = Math.asin(Math.sin(lat1) * Math.cos(angular) + Math.cos(lat1) * Math.sin(angular) * Math.cos(brng));
  const lon2 = lon1 + Math.atan2(Math.sin(brng) * Math.sin(angular) * Math.cos(lat1), Math.cos(angular) - Math.sin(lat1) * Math.sin(lat2));
  return { lat: lat2 * 180 / Math.PI, lon: lon2 * 180 / Math.PI, alt_m };
}

export function orbitPath(center: Point, radiusM: number, count: number, altitudeM: number): Point[] {
  const points: Point[] = [];
  const n = Math.max(8, count);
  for (let i = 0; i <= n; i += 1) points.push(destination(center, (360 / n) * i, radiusM, altitudeM));
  return points;
}

export function corridorPath(centerline: Point[], widthM: number, spacingM: number, altitudeM: number): Point[] {
  if (centerline.length < 2) return [];
  const bearing = bearingDeg(centerline[0], centerline[centerline.length - 1]);
  const passes = Math.max(1, Math.ceil(widthM / spacingM));
  const out: Point[] = [];
  for (let i = 0; i < passes; i += 1) {
    const offset = passes === 1 ? 0 : -widthM / 2 + (widthM * i) / (passes - 1);
    const sideBearing = bearing + (offset >= 0 ? 90 : -90);
    const shifted = centerline.map((p) => destination(p, sideBearing, Math.abs(offset), altitudeM));
    out.push(...(i % 2 === 0 ? shifted : shifted.reverse()));
  }
  return out;
}

function orientation(a: Point, b: Point, c: Point): number {
  const value = (b.lon - a.lon) * (c.lat - b.lat) - (b.lat - a.lat) * (c.lon - b.lon);
  if (Math.abs(value) < 1e-12) return 0;
  return value > 0 ? 1 : 2;
}

function segmentsIntersect(a: Point, b: Point, c: Point, d: Point): boolean {
  const o1 = orientation(a, b, c);
  const o2 = orientation(a, b, d);
  const o3 = orientation(c, d, a);
  const o4 = orientation(c, d, b);
  return o1 !== o2 && o3 !== o4;
}

export function polygonSelfIntersects(points: Point[]): boolean {
  if (points.length < 4) return false;
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    for (let j = i + 1; j < points.length; j += 1) {
      if (Math.abs(i - j) <= 1 || (i === 0 && j === points.length - 1)) continue;
      const c = points[j];
      const d = points[(j + 1) % points.length];
      if (segmentsIntersect(a, b, c, d)) return true;
    }
  }
  return false;
}
