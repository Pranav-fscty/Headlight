// Needs real layout, so it runs in Chrome against the running app: npm run test:browser
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright-core";

const URL = process.env.HEADLIGHT_URL ?? "http://localhost:8000";

for (const [width, height] of [
  [1920, 950],
  [1366, 650],
  [390, 750],
]) {
  test(`a clicked layer stays where it is at ${width}x${height}`, async () => {
    const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? "chrome" });
    try {
      const page = await browser.newPage({ viewport: { width, height } });
      await page.goto(`${URL}/layers?tour=drink`);
      // The model may still be loading.
      await page
        .getByRole("button", { name: /^Show head/ })
        .first()
        .waitFor({ timeout: 120_000 });
      // Below the open layer, above it, the sentence itself, and back down.
      // Never the same layer twice in a row, so every click opens another one.
      for (const scroll of [0, 150, 320]) {
        for (const name of ["Layer 11", "Layer 2", "Start", "Layer 5", "Layer 10"]) {
          await page.evaluate((y) => window.scrollTo(0, y), scroll);
          const row = page.getByRole("button", { name, exact: true });
          // The row itself, because an open layer need not be a button any more.
          const item = page.locator(`#layer-${name === "Start" ? -1 : name.split(" ")[1]}`);
          const where = async () => ({
            scroll: await page.evaluate(() => window.scrollY),
            top: Math.round((await item.boundingBox()).y),
          });
          const before = await where();
          // Playwright would scroll a hidden row into view by itself.
          if (before.top < 0 || before.top > height - 44) continue;
          await row.click();
          await page.waitForLoadState("networkidle");
          await page.waitForTimeout(300);
          assert.deepEqual(await where(), before, `${name}, scrolled to ${scroll}`);
        }
      }
    } finally {
      await browser.close();
    }
  });
}
