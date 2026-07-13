import { describe, expect, it } from "vitest";
import type { StyleSpecification } from "maplibre-gl";
import { offlineStyle, styleFor } from "../src/mapStyle";

describe("offline map style", () => {
  it("does not require network or missing /tiles raster sources", () => {
    expect(styleFor("offline")).toBe(offlineStyle);
    expect(Object.keys(offlineStyle.sources ?? {})).toHaveLength(0);
    const style: StyleSpecification = offlineStyle;
    const styleText = JSON.stringify(style);
    expect(styleText).not.toContain("/tiles/");
    expect(styleText).not.toContain("http");
  });
});
