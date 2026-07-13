/**
 * Centralized overlay layer architecture.
 *
 * Layer order (bottom → top):
 *   map        : the MapLibre canvas
 *   annotation : draggable map markers (vertices, rotation handle, drone)
 *   chrome     : map controls, scale bar, coord readout
 *   hint       : transient on-map hint bubble
 *   sheet      : bottom mission sheet
 *   floating   : primary CTA, tools launcher, sim bar, top bar, right rail
 *   popover    : menus opened from chrome (basemap, tools drawer, more menu)
 *   modal      : full-screen overlays (first-run onboarding, wizards)
 *   toast      : transient confirmation/error messages
 *   alert      : safety-critical blockers that must always be visible
 *
 * Use ONLY these tokens — never hand-code z-index numbers in CSS or inline
 * styles. The CSS variables in styles.css must mirror this enum.
 */
export const Z = {
  map: 0,
  annotation: 5,
  chrome: 10,
  hint: 15,
  sheet: 20,
  floating: 30,
  popover: 40,
  modal: 50,
  toast: 60,
  alert: 70
} as const;

export type Layer = keyof typeof Z;

/**
 * Notify the layout system that the bottom sheet has resized so that any
 * bottom-anchored floating overlay (CTA, tools launcher, sim bar, right rail)
 * can stay above it. CSS uses calc(var(--sheet-h) + Xpx).
 */
export function setSheetHeight(px: number): void {
  document.documentElement.style.setProperty("--sheet-h", `${Math.round(px)}px`);
}

/** Read the current sheet height in pixels (used by tests & hit-testing). */
export function getSheetHeight(): number {
  const v = getComputedStyle(document.documentElement).getPropertyValue("--sheet-h").trim();
  if (v.endsWith("px")) return parseFloat(v);
  return 168;
}
