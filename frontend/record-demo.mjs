import { chromium } from "@playwright/test";
import { copyFile, mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";

const output = resolve(process.argv[2] ?? "../work/evidencegraph-demo.webm");
const recordingDirectory = resolve("../work/demo-recordings");
await mkdir(recordingDirectory, { recursive: true });
const browser = await chromium.launch({ channel: process.env.PLAYWRIGHT_CHANNEL || "chrome" });
const context = await browser.newContext({
  baseURL: "http://127.0.0.1:4173",
  viewport: { width: 1440, height: 900 },
  recordVideo: { dir: recordingDirectory, size: { width: 1440, height: 900 } },
});
const page = await context.newPage();
const video = page.video();
const start = performance.now();
let recordedPath;
const wait = (milliseconds) => page.waitForTimeout(milliseconds);

async function caption(text, full = false) {
  await page.evaluate(({ text, full }) => {
    document.getElementById("evidencegraph-demo-caption")?.remove();
    const el = document.createElement("div");
    el.id = "evidencegraph-demo-caption";
    el.textContent = text;
    Object.assign(el.style, {
      position: "fixed", zIndex: "2147483647", pointerEvents: "none",
      color: "#ffffff", background: full ? "#111827" : "rgba(17,24,39,.96)",
      font: full ? "600 34px/1.55 system-ui" : "500 18px/1.45 system-ui",
      whiteSpace: "pre-line", textAlign: "center", padding: full ? "80px" : "12px 22px",
      ...(full ? { inset: "0", display: "grid", placeContent: "center" }
        : { bottom: "16px", left: "50%", transform: "translateX(-50%)", maxWidth: "900px", borderRadius: "8px" }),
    });
    document.body.append(el);
  }, { text, full });
}

try {
  await page.goto("http://127.0.0.1:4173/");
  await page.getByRole("button", { name: "Backend ready. Check backend again" }).waitFor();
  await caption("EvidenceGraph\nAn evidence-grounded research assistant\n30 research papers · Local model · Inspectable citations", true);
  await wait(9000);
  await caption("Ask a comparative research question across the indexed papers.");
  const question = "How do ReAct and Reflexion differ in their use of feedback?";
  await page.getByLabel("Research question").fill(question);
  await wait(7000);
  const responsePromise = page.waitForResponse((response) => response.request().method() === "PUT" && response.url().includes("/api/research/sessions/"));
  await page.getByRole("button", { name: "Run research" }).click();
  const response = await responsePromise;
  if (response.status() !== 202) throw new Error(`Research start failed: ${response.status()}`);
  const { session_id: sessionId } = await response.json();
  await page.getByRole("heading", { name: "Research in progress" }).waitFor();
  await caption("The agent plans subquestions, searches the corpus and records its progress.");
  await page.getByText("Cited answer", { exact: true }).waitFor({ timeout: 195000 });
  const saved = await page.request.get(`/api/research/sessions/${sessionId}`);
  const record = await saved.json();
  if (!saved.ok() || record.status !== "completed" || record.result.answer.status !== "answered") {
    throw new Error("The demo requires a genuinely completed cited answer");
  }
  const result = record.result;
  if (result.state.answer.citation_validation !== "references_and_quotes_checked") throw new Error("Citations not checked");
  await writeFile(resolve("../work/demo-session.json"), JSON.stringify(record, null, 2), "utf8");
  await caption("The completed answer synthesizes evidence from the two papers. Each cited claim links to its supporting source.");
  await page.getByRole("heading", { name: question }).scrollIntoViewIfNeeded();
  await wait(17000);
  const first = result.answer.claims[0].evidence[0];
  await page.getByRole("button", { name: `Inspect citation ${first.source_id}`, exact: true }).first().click();
  const source = result.sources.find((source) => source.source_id === first.source_id);
  const card = page.getByRole("article", { name: `Source ${first.source_id}, ${source.title}` });
  await card.locator("blockquote").first().waitFor();
  await caption("Inspect the citation: exact quotation, document title, physical PDF page and original passage.");
  await card.scrollIntoViewIfNeeded();
  await wait(18000);
  await page.getByRole("button", { name: /Action trace/ }).click();
  await page.getByRole("heading", { name: "Research action trace" }).waitFor();
  await caption("Inspect the actual search plan, executed tools, evidence coverage and stopping decision.");
  await wait(10000);
  await page.getByText("Retrieval stopped", { exact: true }).first().scrollIntoViewIfNeeded();
  await wait(10000);
  await page.reload();
  await page.getByText("Cited answer", { exact: true }).waitFor({ timeout: 15000 });
  await caption("The finished research session survives a page refresh and can be reopened from history.");
  await wait(13000);
  await caption("Measured comparison on 74 answerable questions\nDense 13 · Hybrid 35 · Adaptive 43 complete supported answers\nModel-graded results; 100 benchmark questions in total", true);
  const remaining = Math.max(8000, 145000 - (performance.now() - start));
  await wait(remaining);
  recordedPath = await video.path();
} finally {
  await context.close();
  await browser.close();
}
await copyFile(recordedPath, output);
console.log(`Recorded ${output} (${Math.round((performance.now() - start) / 1000)} seconds)`);
