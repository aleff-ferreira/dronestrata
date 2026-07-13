import type { StyleSpecification } from "maplibre-gl";
import type { Basemap } from "./core/models";

export const vectorStyleUrl = "https://tiles.openfreemap.org/styles/liberty";

export const satelliteStyle: StyleSpecification = {
  version: 8,
  sources: {
    satellite: {
      type: "raster",
      tiles: [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
      ],
      tileSize: 256,
      maxzoom: 19,
      attribution: "Imagery © Esri"
    }
  },
  layers: [
    { id: "satellite-bg", type: "background", paint: { "background-color": "#0d1117" } },
    { id: "satellite", type: "raster", source: "satellite" }
  ]
};

export const hybridStyle: StyleSpecification = {
  version: 8,
  glyphs: "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf",
  sources: {
    satellite: {
      type: "raster",
      tiles: [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
      ],
      tileSize: 256,
      maxzoom: 19,
      attribution: "Imagery © Esri"
    },
    labels: {
      type: "raster",
      tiles: [
        "https://stamen-tiles.a.ssl.fastly.net/toner-labels/{z}/{x}/{y}.png"
      ],
      tileSize: 256,
      maxzoom: 18,
      attribution: "Labels © Stamen Design"
    }
  },
  layers: [
    { id: "hybrid-bg", type: "background", paint: { "background-color": "#0d1117" } },
    { id: "hybrid-imagery", type: "raster", source: "satellite" },
    { id: "hybrid-labels", type: "raster", source: "labels", paint: { "raster-opacity": 0.85 } }
  ]
};

export const topographicStyle: StyleSpecification = {
  version: 8,
  sources: {
    topo: {
      type: "raster",
      tiles: [
        "https://a.tile.opentopomap.org/{z}/{x}/{y}.png",
        "https://b.tile.opentopomap.org/{z}/{x}/{y}.png",
        "https://c.tile.opentopomap.org/{z}/{x}/{y}.png"
      ],
      tileSize: 256,
      maxzoom: 17,
      attribution: "© OpenTopoMap (CC-BY-SA), © OpenStreetMap contributors"
    }
  },
  layers: [
    { id: "topo-bg", type: "background", paint: { "background-color": "#dcdcdc" } },
    { id: "topo", type: "raster", source: "topo" }
  ]
};

export const offlineStyle: StyleSpecification = {
  version: 8,
  sources: {},
  layers: [
    { id: "offline-bg", type: "background", paint: { "background-color": "#172026" } }
  ]
};

export const fallbackStyle: StyleSpecification = {
  version: 8,
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      attribution: "© OpenStreetMap contributors"
    }
  },
  layers: [{ id: "osm", type: "raster", source: "osm" }]
};

export function styleFor(basemap: Basemap): string | StyleSpecification {
  switch (basemap) {
    case "satellite":
      return satelliteStyle;
    case "hybrid":
      return hybridStyle;
    case "topographic":
      return topographicStyle;
    case "offline":
      return offlineStyle;
    case "streets":
    default:
      return vectorStyleUrl;
  }
}
