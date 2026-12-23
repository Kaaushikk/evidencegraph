import { expect, test, type Page } from "@playwright/test";

const source = {
  source_id: "S1",
  document_id: "reflexion",
  title: "Reflexion: Language Agents with Verbal Reinforcement Learning",
  page_number: 1,
  pdf_url: "https://arxiv.org/pdf/2303.11366v1#page=1",
};

function result(question: string, answered = true) {
  return {
    state: {
      run_id: "test-run",
      status: "completed",
      question,
      search_calls: 3,
      model_calls: 4,
      elapsed_seconds: 12.5,
      answer: { citation_validation: answered ? "references_and_quotes_checked" : "not_applicable" },
    },
    answer: {
      status: answered ? "answered" : "insufficient_evidence",
      claims: answered ? [{
        text: "Reflexion stores reflective feedback in an episodic memory buffer.",
        evidence: [{ source_id: "S1", quote: "episodic memory buffer" }],
      }] : [],
      limitations: answered ? [] : ["The requested hardware benchmark is absent from the collection."],
    },
    sources: [source],
  };
}

async function mockHealth(page: Page) {
  await page.route("**/api/health", (route) => route.fulfill({ json: { status: "ready" } }));
}

test("submits valid input, shows actual pending state, renders answer and citation", async ({ page }) => {
  await mockHealth(page);
  const question = "What does Reflexion store?";
  let release!: () => void;
  const wait = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/api/research/answer", async (route) => {
    await wait;
    await route.fulfill({ json: result(question) });
  });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Backend ready. Check backend again" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run research" })).toBeDisabled();
  await page.getByLabel("Research question").fill("   ");
  await expect(page.getByRole("button", { name: "Run research" })).toBeDisabled();
  await page.getByLabel("Research question").fill(question);
  const submitted = page.waitForRequest("**/api/research/answer");
  await page.getByRole("button", { name: "Run research" }).click();
  expect((await submitted).postDataJSON()).toMatchObject({ question, focus_papers: true, expand_parent: true });
  await expect(page.getByRole("heading", { name: "Research in progress" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Researching" })).toBeDisabled();
  release();
  await expect(page.getByRole("heading", { name: question })).toBeVisible();
  await expect(page.getByText("Reflexion stores reflective feedback in an episodic memory buffer.")).toBeVisible();
  await expect(page.getByRole("link", { name: "S1" })).toHaveAttribute("href", source.pdf_url);
  await expect(page.getByText("Citation text checked")).toBeVisible();
  await expect(page.getByText("12.5s")).toBeVisible();
});

test("loads an example and renders an evidence gap on mobile", async ({ page }) => {
  await mockHealth(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/research/answer", (route) => route.fulfill({ json: result(route.request().postDataJSON().question, false) }));
  await page.goto("/");
  await page.getByRole("button", { name: "Compare two agents" }).click();
  await expect(page.getByLabel("Research question")).toHaveValue(/ReAct and Reflexion/);
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByText("Insufficient evidence", { exact: true })).toBeVisible();
  await expect(page.getByText("The requested hardware benchmark is absent from the collection.")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Cited sources" })).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test("shows backend failure and retries the same question", async ({ page }) => {
  await mockHealth(page);
  let attempts = 0;
  const question = "How does feedback work?";
  await page.route("**/api/research/answer", (route) => {
    expect(route.request().postDataJSON().question).toBe(question);
    attempts += 1;
    return attempts === 1
      ? route.fulfill({ status: 503, json: { detail: "Research worker is unavailable" } })
      : route.fulfill({ json: result(question) });
  });
  await page.goto("/");
  await page.getByLabel("Research question").fill(question);
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByRole("alert")).toContainText("Research worker is unavailable");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible();
  expect(attempts).toBe(2);
});

test("renders a real answer from the local research backend", async ({ page }) => {
  test.skip(process.env.EG_LIVE_TEST !== "1", "Requires the local research API and model.");
  test.setTimeout(220_000);
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Backend ready. Check backend again" })).toBeVisible({ timeout: 10_000 });
  await page.screenshot({ path: test.info().outputPath("workspace.png"), fullPage: true });
  await page.getByLabel("Research question").fill("What does Reflexion store in its episodic memory buffer?");
  const response = page.waitForResponse("**/api/research/answer", { timeout: 195_000 });
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByRole("heading", { name: "Research in progress" })).toBeVisible();
  const live = await response;
  expect(live.status()).toBe(200);
  const data = await live.json();
  expect(data.state.answer.model).toContain("ollama/");
  expect(data.answer.status).toBe("answered");
  expect(data.answer.claims.length).toBeGreaterThan(0);
  expect(data.state.answer.citation_validation).toBe("references_and_quotes_checked");
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible({ timeout: 10_000 });
  await expect(page.getByRole("heading", { name: /Cited sources/ })).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("live-answer.png"), fullPage: true });
  console.log(`Live research: ${data.state.run_id}, ${data.answer.claims.length} claims, ${data.state.search_calls} searches, ${data.state.elapsed_seconds.toFixed(1)}s.`);
});
