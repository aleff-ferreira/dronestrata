import { haversineM } from "../core/geo";
import type { Point } from "../core/models";

/**
 * Douglas–Peucker simplification keyed on Haversine metres.
 * Pure function with no DOM/MapLibre dependency.
 */
export function simplify(points: Point[], toleranceM: number): Point[] {
  if (points.length <= 2) return points.slice();
  const keep = new Array(points.length).fill(false);
  keep[0] = true;
  keep[points.length - 1] = true;
  const stack: [number, number][] = [[0, points.length - 1]];
  while (stack.length) {
    const [lo, hi] = stack.pop()!;
    let maxDist = 0;
    let maxIdx = -1;
    for (let i = lo + 1; i < hi; i += 1) {
      const d = perpendicularDistanceM(points[i], points[lo], points[hi]);
      if (d > maxDist) { maxDist = d; maxIdx = i; }
    }
    if (maxIdx !== -1 && maxDist > toleranceM) {
      keep[maxIdx] = true;
      stack.push([lo, maxIdx]);
      stack.push([maxIdx, hi]);
    }
  }
  return points.filter((_, i) => keep[i]);
}

function perpendicularDistanceM(p: Point, a: Point, b: Point): number {
  const ax = a.lon, ay = a.lat;
  const bx = b.lon, by = b.lat;
  const px = p.lon, py = p.lat;
  const dx = bx - ax, dy = by - ay;
  const lenSq = dx * dx + dy * dy;
  let t = lenSq ? ((px - ax) * dx + (py - ay) * dy) / lenSq : 0;
  t = Math.max(0, Math.min(1, t));
  const proj = { lat: ay + dy * t, lon: ax + dx * t };
  return haversineM(p, proj);
}
