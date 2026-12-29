import { expect, test, type Page } from "@playwright/test";
import type { SessionDetail, SessionProgress, SessionStatus } from "../src/api";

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
  ocr_recovered: true,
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
          search_result: { mode: "hybrid", hits: [source, otherSource],
            supplemental_hits: [{ ...otherSource, passage_id: "ocr-fixture", window_id: "ocr-window", ocr_recovered: true }] }, passage_result: null,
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

function session(id: string, question: string, status: SessionStatus, answered = true, revision = 1): SessionDetail {
  const answer = result(question, answered);
  answer.state.run_id = id;
  const completed = status === "completed";
  return {
    session_id: id, question, status, revision, updated_at: "2026-12-24T19:30:00Z", error: null,
    progress: { search_calls: completed ? 2 : 0, retrieval_rounds: completed ? 2 : 0,
      model_calls: completed ? 4 : 0, elapsed_seconds: completed ? 12.5 : 0,
      trace: (completed ? answer.state.trace : answer.state.trace.slice(0, 1)) as SessionProgress["trace"] },
    result: completed ? answer as SessionDetail["result"] : null,
  };
}

async function mockSessions(page: Page, options: { answered?: boolean; wait?: Promise<void>; failFirst?: boolean; interrupt?: boolean; unsafeLinks?: boolean; streamFailures?: number } = {}) {
  const records = new Map<string, SessionDetail>();
  const submissions: string[] = [];
  const resumes: string[] = [];
  const streams = new Map<string, number>();
  const answered = options.answered ?? true;
  await page.route("**/api/research/sessions", (route) => route.fulfill({ json: [...records.values()] }));
  await page.route("**/api/research/sessions/*", (route) => {
    const id = new URL(route.request().url()).pathname.split("/").at(-1)!;
    if (route.request().method() === "PUT") {
      const question = route.request().postDataJSON().question;
      submissions.push(id);
      if (options.failFirst && submissions.length === 1) {
        records.set(id, session(id, question, "pending"));
        return route.fulfill({ status: 503, json: { detail: "Research worker is unavailable" } });
      }
      if (!records.has(id) || records.get(id)!.status === "pending") records.set(id, session(id, question, options.interrupt ? "interrupted" : "running"));
      return route.fulfill({ status: 202, json: records.get(id) });
    }
    return route.fulfill({ status: records.has(id) ? 200 : 404, json: records.get(id) ?? { detail: "Research session not found" } });
  });
  await page.route("**/api/research/sessions/*/resume", (route) => {
    const id = new URL(route.request().url()).pathname.split("/").at(-2)!;
    resumes.push(id);
    records.set(id, session(id, records.get(id)!.question, "running", answered, 2));
    return route.fulfill({ status: 202, json: records.get(id) });
  });
  await page.route("**/api/research/sessions/*/events", async (route) => {
    const id = new URL(route.request().url()).pathname.split("/").at(-2)!;
    const count = (streams.get(id) ?? 0) + 1;
    streams.set(id, count);
    if (count <= (options.streamFailures ?? 0)) return route.abort("connectionfailed");
    const record = records.get(id)!;
    if (options.wait && count === 1) {
      record.revision += 1;
      record.progress.retrieval_rounds = 1;
      record.progress.trace = result(record.question).state.trace.slice(0, 3) as SessionProgress["trace"];
    } else {
      await options.wait;
      const completed = session(id, record.question, "completed", answered, record.revision + 1);
      if (options.unsafeLinks && completed.result) {
        completed.result.sources = [
          { ...source, pdf_url: "javascript:alert(1)", context_passage: { ...passage, pdf_url: "javascript:alert(1)" } },
          { ...otherSource, pdf_url: "https://user:password@arxiv.org/pdf/fake" },
        ] as NonNullable<SessionDetail["result"]>["sources"];
      }
      records.set(id, completed);
    }
    const data = records.get(id)!;
    await route.fulfill({ contentType: "text/event-stream", body: `id: ${data.revision}\nevent: progress\ndata: ${JSON.stringify(data)}\n\n` });
  });
  return { records, submissions, resumes, streams };
}

test("submits valid input, shows actual pending state, renders answer and citation", async ({ page }) => {
  await mockHealth(page);
  const question = "What does Reflexion store?";
  let release!: () => void;
  const wait = new Promise<void>((resolve) => { release = resolve; });
  const mocked = await mockSessions(page, { wait });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Backend ready. Check backend again" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run research" })).toBeDisabled();
  await page.getByLabel("Research question").fill("   ");
  await expect(page.getByRole("button", { name: "Run research" })).toBeDisabled();
  await page.getByLabel("Research question").fill(question);
  const submitted = page.waitForRequest((request) => request.method() === "PUT" && request.url().includes("/api/research/sessions/"));
  await page.getByRole("button", { name: "Run research" }).click();
  expect((await submitted).postDataJSON()).toMatchObject({ question, focus_papers: true, expand_parent: true });
  await expect(page.getByRole("heading", { name: "Research in progress" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Researching", exact: true })).toBeDisabled();
  await expect(page.getByLabel("Recorded research progress").getByText("Round 1: search uncovered subquestions")).toBeVisible();
  await page.reload();
  await expect(page.getByRole("heading", { name: "Research in progress" })).toBeVisible();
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
  await expect(additional.getByText(/OCR-recovered text/)).toBeVisible();
  await expect(card.getByText(/OCR-recovered text/)).toHaveCount(0);
  await page.getByRole("button", { name: "Answer", exact: true }).click();
  await expect(page.getByText("Reflexion stores reflective feedback in an episodic memory buffer.")).toBeVisible();
  await page.reload();
  await expect(page.getByText("Reflexion stores reflective feedback in an episodic memory buffer.")).toBeVisible();
  expect(mocked.submissions).toHaveLength(1);
});

test("inspects recorded search rounds, tool details, failures and fetched passages", async ({ page }) => {
  await mockHealth(page);
  await mockSessions(page);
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
  await expect(hybrid.getByText("Supplemental OCR candidates")).toBeVisible();
  const hit = hybrid.locator(".retrieved-hit").filter({ hasText: source.title });
  await hit.getByText(source.title, { exact: true }).click();
  await expect(hit.locator(".passage-text")).toContainText("Reflexion maintains reflective text");
  await hit.getByRole("button", { name: "Inspect answer context S1" }).click();
  await expect(page.getByRole("article", { name: `Source S1, ${source.title}` })).toBeFocused();
});

test("loads an example and renders an evidence gap on mobile", async ({ page }) => {
  await mockHealth(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await mockSessions(page, { answered: false });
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
  const question = "How does feedback work?";
  const mocked = await mockSessions(page, { failFirst: true });
  await page.goto("/");
  await page.getByLabel("Research question").fill(question);
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByRole("alert")).toContainText("Research worker is unavailable");
  await page.getByRole("button", { name: "Resume session" }).click();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible();
  expect(mocked.submissions).toHaveLength(2);
  expect(mocked.submissions[0]).toBe(mocked.submissions[1]);
});

test("restores an interrupted session and resumes its existing ID", async ({ page }) => {
  await mockHealth(page);
  const mocked = await mockSessions(page, { interrupt: true });
  await page.goto("/");
  await page.getByLabel("Research question").fill("Resume my research");
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByRole("button", { name: "Resume session" })).toBeVisible();
  await page.reload();
  await page.getByRole("button", { name: "Resume session" }).click();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible();
  expect(mocked.submissions).toHaveLength(1);
  expect(mocked.resumes).toEqual(mocked.submissions);
  await expect(page.getByRole("region", { name: "Saved research sessions" }).getByText("Completed")).toBeVisible();
});

test("renders untrusted evidence literally and suppresses unsafe document links", async ({ page }) => {
  await mockHealth(page);
  await mockSessions(page, { unsafeLinks: true });
  await page.goto("/");
  await page.getByLabel("Research question").fill("Inspect untrusted documents");
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Inspect citation S1" }).click();
  const card = page.getByRole("article", { name: `Source S1, ${source.title}` });
  await expect(card.locator(".passage-text")).toContainText("<img src=x onerror=alert(1)>");
  await expect(card.locator("img")).toHaveCount(0);
  await expect(card.getByRole("link")).toHaveCount(0);
  await page.getByRole("button", { name: "All context (2)" }).click();
  const additional = page.getByRole("article", { name: `Source S2, ${otherSource.title}` });
  await expect(additional.getByRole("link")).toHaveCount(0);
});

test("bounds progress reconnection attempts and recovers the same session", async ({ page }) => {
  test.setTimeout(55_000);
  await mockHealth(page);
  const mocked = await mockSessions(page, { streamFailures: 8 });
  await page.goto("/");
  await page.getByLabel("Research question").fill("Recover after the progress connection fails");
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByRole("alert")).toContainText("Research progress connection was lost", { timeout: 45_000 });
  const id = mocked.submissions[0];
  expect(mocked.streams.get(id)).toBe(8);
  await page.getByRole("button", { name: "Resume session" }).click();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible();
  expect(mocked.submissions.every((submitted) => submitted === id)).toBe(true);
});

test("renders a real answer from the local research backend", async ({ page }) => {
  test.skip(process.env.EG_LIVE_TEST !== "1", "Requires the local research API and model.");
  test.setTimeout(220_000);
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Backend ready. Check backend again" })).toBeVisible({ timeout: 10_000 });
  await page.screenshot({ path: test.info().outputPath("workspace.png"), fullPage: true });
  await page.getByLabel("Research question").fill("What does Reflexion store in its episodic memory buffer?");
  const response = page.waitForResponse((response) => response.request().method() === "PUT" && response.url().includes("/api/research/sessions/"));
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByRole("heading", { name: "Research in progress" })).toBeVisible();
  const live = await response;
  expect(live.status()).toBe(202);
  const sessionId = (await live.json()).session_id;
  await page.reload();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible({ timeout: 195_000 });
  const saved = await page.request.get(`/api/research/sessions/${sessionId}`);
  expect(saved.status()).toBe(200);
  const record = await saved.json();
  expect(record.status).toBe("completed");
  const data = record.result;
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
  await page.reload();
  await expect(page.getByText("Cited answer", { exact: true })).toBeVisible({ timeout: 10_000 });
  console.log(`Live research: ${data.state.run_id}, ${data.answer.claims.length} claims, ${data.state.search_calls} searches, ${data.state.elapsed_seconds.toFixed(1)}s.`);
});
