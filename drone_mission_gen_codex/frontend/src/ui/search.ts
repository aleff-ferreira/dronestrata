export interface SearchResult {
  title: string;
  subtitle: string;
  lat: number;
  lon: number;
  importance?: number;
}

const COORD_RE = /^\s*(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)\s*$/;

export function parseCoordinate(input: string): SearchResult | null {
  const m = input.match(COORD_RE);
  if (!m) return null;
  const lat = Number(m[1]);
  const lon = Number(m[2]);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
  return {
    title: `${lat.toFixed(6)}, ${lon.toFixed(6)}`,
    subtitle: "Coordinate",
    lat,
    lon,
    importance: 1
  };
}

export async function geocode(query: string, signal?: AbortSignal): Promise<SearchResult[]> {
  const url = `https://nominatim.openstreetmap.org/search?format=json&addressdetails=1&limit=6&q=${encodeURIComponent(query)}`;
  const response = await fetch(url, {
    signal,
    headers: { "Accept-Language": "en" }
  });
  if (!response.ok) throw new Error(`geocode failed: ${response.status}`);
  const raw = await response.json() as Array<{
    display_name: string;
    lat: string;
    lon: string;
    type?: string;
    class?: string;
    importance?: number;
    address?: Record<string, string>;
  }>;
  return raw
    .map((item) => {
      const parts = item.display_name.split(",").map((s) => s.trim());
      const title = parts[0] ?? item.display_name;
      const subtitle = parts.slice(1).join(", ");
      return {
        title,
        subtitle: subtitle || (item.class ?? item.type ?? ""),
        lat: Number(item.lat),
        lon: Number(item.lon),
        importance: item.importance
      } as SearchResult;
    })
    .filter((r) => Number.isFinite(r.lat) && Number.isFinite(r.lon))
    .sort((a, b) => (b.importance ?? 0) - (a.importance ?? 0));
}

export function debounce<T extends (...args: any[]) => unknown>(fn: T, ms: number): T {
  let timer: number | undefined;
  return ((...args: Parameters<T>) => {
    if (timer !== undefined) window.clearTimeout(timer);
    timer = window.setTimeout(() => fn(...args), ms);
  }) as T;
}
