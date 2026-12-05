import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const axe = readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");
const url = process.env.WATTCAST_TEST_URL || "http://127.0.0.1:8000";
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true });
const errors = [];
try {
  for (const width of [1440, 1024, 768, 390, 320]) {
    const page = await browser.newPage({ viewport: {width, height: 900} });
    page.on("pageerror", e => errors.push(e.message));
    page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
    await page.goto(url);
    await page.locator("#chart svg path").first().waitFor({timeout: 60000});
    assert.ok(await page.locator("#chart svg").evaluate(svg => svg.viewBox.baseVal.height >= 230));
    assert.match(await page.locator("#peak-value").innerText(), /MW/);
    assert.ok(await page.locator(".brand img").evaluate(img => img.naturalWidth > 0));
    await page.locator("[data-days='13']").click();
    await page.locator("[data-days='3']").click();
    await page.locator("#chart svg path").first().waitFor();
    await page.locator("summary").focus();
    await page.keyboard.press("Enter");
    await page.locator("#table tbody tr").first().waitFor();
    const count = await page.locator("#table tbody tr").count();
    assert.ok(count > 24 && count <= 100);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.locator("#chart rect").hover();
    assert.ok(await page.locator("#tooltip").isVisible());
    await page.mouse.move(0,0);
    await page.evaluate(axe);
    const violations = await page.evaluate(async () => (await axe.run(document, {
      runOnly: ["wcag2a","wcag2aa","wcag21a","wcag21aa","wcag22aa"] })).violations.map(v => [v.id,v.nodes.map(n=>n.target)]));
    assert.deepEqual(violations, []);
    console.log(width, "px,", count, "hourly rows, accessibility checks passed");
    for (const [label, file, selector] of [["Track record","track-record.html","#live dd"],["Method","method.html","#model-line"],["About","about.html","main h1"]]) {
      await page.getByRole("link", {name:label, exact:true}).click();
      assert.equal(new URL(page.url()).pathname, "/"+file);
      assert.equal(await page.locator('nav [aria-current="page"]').innerText(), label);
      await page.reload();
      if (label === "About") assert.equal(await page.locator("h1").innerText(), "About wattCast");
      await page.waitForFunction(sel => !document.querySelector(sel)?.textContent.includes("Loading"), selector);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.evaluate(axe);
      assert.deepEqual(await page.evaluate(async () => (await axe.run(document, {
        runOnly:["wcag2a","wcag2aa","wcag21a","wcag21aa","wcag22aa"]})).violations.map(v=>v.id)), []);
    }
    for (const slug of ["method","track-record"]) {
      await page.goto(url+"/#"+slug);
      await page.waitForURL("**/"+slug+".html");
    }
    await page.close();
  }
  assert.deepEqual(errors, []);
  const page = await browser.newPage();
  await page.route("**/forecast", route => route.fulfill({status:503, body:"Unavailable"}));
  await page.goto(url);
  await page.locator("#retry").waitFor();
  assert.equal(await page.locator("#peak-value").innerText(), "Unavailable");
  await page.getByRole("link", {name:"Method", exact:true}).click();
  await page.waitForFunction(() => document.querySelector("#model-line").textContent.includes("version"));
  await page.goBack();
  await page.locator("#retry").waitFor();
  await page.unroute("**/forecast");
  const original = await (await page.request.get(new URL("/forecast", url).href)).json();
  await page.route("**/forecast", route => route.fulfill({json: {...original, points: []}}));
  await page.locator("#retry").click();
  await page.getByText("No hourly forecast is available for this day.").waitFor();
  await page.unroute("**/forecast");
  await page.locator("#retry").click();
  await page.locator("#chart svg path").first().waitFor({timeout:60000});
  console.log("Forecast failure, independent model details and recovery passed");
} finally {
  await browser.close();
}
