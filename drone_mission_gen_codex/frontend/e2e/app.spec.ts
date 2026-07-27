import { expect, test } from "@playwright/test";

test("opens the map-first planner shell", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("img", { name: "dronestrata Flight Planner" })).toBeVisible();
  await expect.poll(() => page.locator(".brandMark img").evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0);
  await expect(page.locator("#map")).toBeVisible();
  await expect(page.locator("#searchInput")).toBeVisible();
  await expect(page.locator("#primaryCta")).toBeVisible();
  await expect(page.locator("#sheet")).toBeVisible();
});

test("keeps the dronestrata mark visible on a mobile map", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");

  await expect(page.getByRole("img", { name: "dronestrata Flight Planner" })).toBeVisible();
  await expect(page.locator(".brandMark")).toHaveCSS("width", "36px");
  await expect(page.locator("#map")).toBeVisible();
});
