import { expect, test, type Page } from "@playwright/test";

const passage = {
  passage_id: "passage-reflexion-fixture",
  document_id: "reflexion",
  arxiv_id: "2303.11366v1",
  title: "Reflexion: Language Agents with Verbal Reinforcement Learning",
  page_number: 1,
  pdf_url: "https://arxiv.org/pdf/2303.11366v1#page=1",
  char_start: 0,
  char_end: 120,
  text: "Reflexion maintains reflective text in an episodic memory buffer. <img src=x onerror=alert(1)>",
};
const source = {
  ...passage, source_id: "S1", window_id: "window-reflexion", text: "Reflexion maintains reflective text",
  score: 0.032, score_type: "rrf", context_passage: passage,
};
const otherSource = {
  ...source, source_id: "S2", passage_id: "passage-react-fixture", window_id: "window-react",
  document_id: "react", arxiv_id: "2210.03629v1", title: "ReAct: Synergizing Reasoning and Acting in Language Models",
  pdf_url: "https://arxiv.org/pdf/2210.03629v1#page=2", page_number: 2,
  context_passage: null, text: "ReAct interleaves thoughts and actions.",
};

function result(question: string, answered = true) {
  return {
    state: {
      run_id: "test-run",
      status: "completed",
      question,
      search_calls: 2,
      retrieval_rounds: 2,
      retrieval_stop_reason: "round_limit",
      research_plan: { subquestions: [{ id: "q1", question, queries: ["reflexion episodic memory"], mode: "hybrid" }] },
      evidence_assessment: { sufficient: false, gaps: [question], coverage: [{ subquestion_id: "q1", status: "weak_match" }] },
      tool_history: [
        {
          call_id: "t1", status: "ok", elapsed_seconds: 0.125, subquestion_id: "q1", error: null,
          call: { tool: "hybrid_search", arguments: { query: "reflexion episodic memory", top_k: 5, document_id: null, max_page: 2 } },
          search_result: { mode: "hybrid", hits: [source, otherSource] }, passage_result: null,
        },
        {
          call_id: "t2", status: "error", elapsed_seconds: 0.5, subquestion_id: "q1",
          call: { tool: "keyword_search", arguments: { query: "feedback storage", top_k: 5, document_id: "reflexion", max_page: null } },
          search_result: null, passage_result: null,
          error: { code: "search_unavailable", message: "Search temporarily unavailable", http_status: 503 },
        },
        {
          call_id: "t3", status: "ok", elapsed_seconds: 0.04, subquestion_id: null,
          call: { tool: "fetch_passage", arguments: { passage_id: passage.passage_id } },
          passage_result: { passage }, search_result: null, error: null,
        },
      ],
      trace: [
        { node: "initialize", outcome: "ready", detail: "State validated", call_id: null },
        { node: "plan", outcome: "planned", detail: "Search plan validated", call_id: null },
        { node: "retrieve", outcome: "ready", detail: "Round 1: search uncovered subquestions", call_id: null },
        { node: "tool", outcome: "ok", detail: "hybrid_search: 2 passages", call_id: "t1" },
        { node: "retrieve", outcome: "retry", detail: "Round 2: search uncovered subquestions", call_id: null },
        { node: "tool", outcome: "error", detail: "keyword_search: search_unavailable", call_id: "t2" },
        { node: "tool", outcome: "ok", detail: "fetch_passage: 1 passages", call_id: "t3" },
        { node: "retrieve", outcome: "stopped", detail: "round_limit", call_id: null },
        { node: "synthesize", outcome: "stopped", detail: answered ? "answered" : "insufficient_evidence", call_id: null },
      ],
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
    sources: [source, otherSource],
    evidence_support: answered ? { status: "completed", assessments: [{ claim_index: 1, verdict: "supported" }], retained_claim_indices: [1], repair_attempted: false } : null,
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
  await expect(page.getByRole("button", { name: "Inspect citation S1" })).toBeVisible();
  await expect(page.getByText("Citation text checked")).toBeVisible();
  await expect(page.getByText("12.5s")).toBeVisible();
  await page.getByRole("button", { name: "Inspect citation S1" }).click();
  const card = page.getByRole("article", { name: `Source S1, ${source.title}` });
  await expect(card).toBeFocused();
  await expect(card.locator("blockquote")).toHaveText("episodic memory buffer");
  await expect(card.locator("mark")).toHaveText("episodic memory buffer");
  await expect(card.getByRole("link", { name: /Open PDF/ }).first()).toHaveAttribute("href", source.pdf_url);
  await expect(card.locator(".passage-text")).toContainText("<img src=x onerror=alert(1)>");
  await expect(card.locator("img")).toHaveCount(0);
  await page.getByRole("button", { name: "All context (2)" }).click();
  const additional = page.getByRole("article", { name: `Source S2, ${otherSource.title}` });
  await expect(additional.getByText("Context only")).toBeVisible();
  await page.getByRole("button", { name: "Answer", exact: true }).click();
  await expect(page.getByText("Reflexion stores reflective feedback in an episodic memory buffer.")).toBeVisible();
});

test("inspects recorded search rounds, tool details, failures and fetched passages", async ({ page }) => {
  await mockHealth(page);
  await page.route("**/api/research/answer", (route) => route.fulfill({ json: result(route.request().postDataJSON().question) }));
  await page.goto("/");
  await page.getByLabel("Research question").fill("What does Reflexion store?");
  await page.getByRole("button", { name: "Run research" }).click();
  await page.getByRole("button", { name: "Action trace 2 rounds" }).click();
  await expect(page.getByRole("heading", { name: "Planned subquestions" })).toBeVisible();
  await expect(page.getByText("Round 1: search uncovered subquestions")).toBeVisible();
  await expect(page.getByText("Round 2: search uncovered subquestions")).toBeVisible();
  await expect(page.getByText("Search round limit reached").first()).toBeVisible();
  await expect(page.getByText("Weak match")).toBeVisible();
  const hybrid = page.getByRole("article", { name: "Hybrid search tool call" });
  await expect(hybrid.getByText("reflexion episodic memory", { exact: true })).toBeVisible();
  await expect(hybrid.getByText("All papers · Pages 1–2 · Requested 5 results")).toBeVisible();
  const failed = page.getByRole("article", { name: "Keyword search tool call" });
  await expect(failed.getByRole("alert")).toContainText("Search temporarily unavailable");
  const fetched = page.getByRole("article", { name: "Fetch passage tool call" });
  await fetched.getByText("Inspect fetched original passage").click();
  await expect(fetched.locator(".passage-text")).toContainText("episodic memory buffer");
  await hybrid.getByText("Inspect 2 retrieved passages").click();
  const hit = hybrid.locator(".retrieved-hit").filter({ hasText: source.title });
  await hit.getByText(source.title, { exact: true }).click();
  await expect(hit.locator(".passage-text")).toContainText("Reflexion maintains reflective text");
  await hit.getByRole("button", { name: "Inspect answer context S1" }).click();
  await expect(page.getByRole("article", { name: `Source S1, ${source.title}` })).toBeFocused();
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
  await page.getByRole("button", { name: "Evidence 2" }).click();
  await expect(page.getByRole("article", { name: `Source S1, ${source.title}` })).toBeVisible();
  await expect(page.getByText("Context only").first()).toBeVisible();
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
  const firstCitation = data.answer.claims[0].evidence[0];
  const firstSource = data.sources.find((source: { source_id: string }) => source.source_id === firstCitation.source_id);
  await page.getByRole("button", { name: `Inspect citation ${firstCitation.source_id}`, exact: true }).first().click();
  const card = page.getByRole("article", { name: `Source ${firstCitation.source_id}, ${firstSource.title}` });
  await expect(card.locator("blockquote").first()).toBeVisible();
  await expect(card.locator("blockquote").first()).toContainText(firstCitation.quote);
  await expect(card.locator("mark").first()).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("live-evidence.png"), fullPage: true });
  await page.getByRole("button", { name: /Action trace/ }).click();
  await expect(page.getByRole("heading", { name: "Research action trace" })).toBeVisible();
  await expect(page.locator(".tool-card")).toHaveCount(data.state.tool_history.length);
  await expect(page.locator(".round-event")).toHaveCount(data.state.retrieval_rounds);
  await expect(page.getByText("Retrieval stopped", { exact: true })).toBeVisible();
  const firstSearch = page.locator(".tool-card").filter({ has: page.locator(".tool-results") }).first();
  await firstSearch.locator(".tool-results > summary").click();
  await firstSearch.locator(".retrieved-hit > summary").first().click();
  await expect(firstSearch.locator(".passage-text").first()).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("live-trace.png"), fullPage: true });
  console.log(`Live research: ${data.state.run_id}, ${data.answer.claims.length} claims, ${data.state.search_calls} searches, ${data.state.elapsed_seconds.toFixed(1)}s.`);
});
