import { expect, test } from "@playwright/test";

test("opens the map-first planner shell", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Mini 5 Pro Mission Planner")).toBeVisible();
  await expect(page.locator("#map")).toBeVisible();
  await expect(page.locator("#searchInput")).toBeVisible();
  await expect(page.locator("#primaryCta")).toBeVisible();
  await expect(page.locator("#sheet")).toBeVisible();
});
