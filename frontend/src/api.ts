export interface EvidenceQuote {
  source_id: string;
  quote: string;
}

export interface Claim {
  text: string;
  evidence: EvidenceQuote[];
}

export interface Passage {
  passage_id: string;
  title: string;
  document_id: string;
  arxiv_id: string;
  page_number: number;
  pdf_url: string;
  char_start: number;
  char_end: number;
  text: string;
  ocr_recovered?: boolean | null;
}

export interface SearchHit extends Passage {
  window_id: string;
  score: number;
  score_type: "cosine" | "bm25" | "rrf";
  context_passage: Passage | null;
}

export interface Source extends SearchHit {
  source_id: string;
}

export interface SearchArguments {
  query: string;
  top_k: number;
  document_id: string | null;
  max_page: number | null;
}

export type ToolCall =
  | { tool: "semantic_search" | "keyword_search" | "hybrid_search"; arguments: SearchArguments }
  | { tool: "fetch_passage"; arguments: { passage_id: string } };

export interface ToolRecord {
  call_id: string;
  call: ToolCall;
  status: "ok" | "error";
  elapsed_seconds: number;
  subquestion_id: string | null;
  search_result: { mode: "dense" | "keyword" | "hybrid"; hits: SearchHit[]; supplemental_hits?: SearchHit[] } | null;
  passage_result: { passage: Passage } | null;
  error: { code: string; message: string; http_status: number } | null;
}

export interface TraceEvent {
  node: "initialize" | "plan" | "tool" | "retrieve" | "synthesize";
  outcome: "ready" | "planned" | "blocked" | "ok" | "error" | "retry" | "stopped";
  detail: string;
  call_id: string | null;
}

export interface Subquestion {
  id: string;
  question: string;
  queries: string[];
  mode: "dense" | "keyword" | "hybrid";
}

export type RetrievalStop = "coverage_reached" | "round_limit" | "search_limit" | "tool_limit" | "time_limit" | "no_new_queries";

export interface EvidenceAssessment {
  sufficient: boolean;
  gaps: string[];
  coverage: { subquestion_id: string; status: "not_searched" | "search_failed" | "no_hits" | "weak_match" | "candidate_found" }[];
}

export interface ResearchResult {
  state: {
    run_id: string;
    question: string;
    status: "completed";
    search_calls: number;
    retrieval_rounds: number;
    retrieval_stop_reason: RetrievalStop | null;
    research_plan: { subquestions: Subquestion[] } | null;
    evidence_assessment: EvidenceAssessment | null;
    tool_history: ToolRecord[];
    trace: TraceEvent[];
    model_calls: number;
    elapsed_seconds: number;
    answer: {
      citation_validation: "references_and_quotes_checked" | "not_applicable";
    } | null;
  };
  answer: {
    status: "answered" | "insufficient_evidence";
    claims: Claim[];
    limitations: string[];
  };
  sources: Source[];
  evidence_support?: {
    status: "completed" | "attribution_blocked" | "unavailable" | "invalid_result";
    assessments: { claim_index: number; verdict: string }[];
    retained_claim_indices: number[];
    repair_attempted: boolean;
  } | null;
}

export const QUESTION_LIMIT = 1000;

export type SessionStatus = "pending" | "running" | "interrupted" | "failed" | "completed";

export interface SessionProgress {
  search_calls: number;
  retrieval_rounds: number;
  model_calls: number;
  elapsed_seconds: number;
  trace: TraceEvent[];
}

export interface SessionSummary {
  session_id: string;
  question: string;
  status: SessionStatus;
  revision: number;
  updated_at: string;
  error: string | null;
  progress: SessionProgress;
}

export interface SessionDetail extends SessionSummary {
  result: ResearchResult | null;
}

export async function checkBackend(signal: AbortSignal): Promise<boolean> {
  const response = await fetch("/api/health", { signal, cache: "no-store" });
  if (!response.ok) return false;
  const status: { status?: string } = await response.json();
  return status.status === "ready";
}

class ResearchApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function requestJson<T>(path: string, signal: AbortSignal, options: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    ...options,
    cache: "no-store",
    signal: AbortSignal.any([signal, AbortSignal.timeout(20_000)]),
  });
  if (!response.ok) {
    const body: { detail?: string | { message?: string } } = await response.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : body.detail?.message;
    throw new ResearchApiError(response.status, detail || `Research request failed (HTTP ${response.status}).`);
  }
  return response.json() as Promise<T>;
}

export function startResearch(sessionId: string, question: string, signal: AbortSignal): Promise<SessionDetail> {
  return requestJson(sessionPath(sessionId), signal, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      planner_mode: "model",
      expand_parent: true,
      focus_papers: true,
      limits: { max_wall_seconds: 180 },
    }),
  });
}

function sessionPath(id: string) { return `/api/research/sessions/${encodeURIComponent(id)}`; }

export function getSession(id: string, signal: AbortSignal): Promise<SessionDetail> {
  return requestJson(sessionPath(id), signal);
}

export function resumeResearch(id: string, signal: AbortSignal): Promise<SessionDetail> {
  return requestJson(`${sessionPath(id)}/resume`, signal, { method: "POST" });
}

export function listSessions(signal: AbortSignal): Promise<SessionSummary[]> {
  return requestJson("/api/research/sessions", signal);
}

export function validateCompletedResult(result: ResearchResult | null): ResearchResult {
  if (!result) throw new Error("The saved session does not contain a completed answer.");
  if (result.state?.status !== "completed" || !Array.isArray(result.answer?.claims) ||
      !Array.isArray(result.answer?.limitations) || !Array.isArray(result.sources) ||
      !Array.isArray(result.state.trace) || !Array.isArray(result.state.tool_history) ||
      !["answered", "insufficient_evidence"].includes(result.answer.status)) {
    throw new Error("The backend returned an incomplete research response.");
  }
  return result;
}

export function isSessionMissing(error: unknown) {
  return error instanceof ResearchApiError && error.status === 404;
}

export function watchSession(
  id: string, signal: AbortSignal, onProgress: (summary: SessionSummary) => void,
  onConnection: (connected: boolean) => void,
): Promise<SessionDetail> {
  return new Promise((resolve, reject) => {
    let stream: EventSource | undefined;
    let retry: number | undefined;
    let settled = false;
    let failures = 0;
    let lastRevision = -1;
    const deadline = window.setTimeout(() => fail(new Error("Research progress timed out. Reopen the saved session to check its status.")), 330_000);
    function close() {
      stream?.close();
      if (retry !== undefined) window.clearTimeout(retry);
      stream = undefined;
      retry = undefined;
    }
    function fail(error: Error) {
      if (settled) return;
      settled = true;
      close();
      window.clearTimeout(deadline);
      signal.removeEventListener("abort", abort);
      reject(error);
    }
    function abort() {
      fail(new DOMException("Session view closed", "AbortError"));
    }
    function finish(detail: SessionDetail) {
      if (settled) return;
      settled = true;
      close();
      window.clearTimeout(deadline);
      signal.removeEventListener("abort", abort);
      resolve(detail);
    }
    function reconnect() {
      if (settled || signal.aborted) return;
      close();
      onConnection(false);
      failures += 1;
      if (failures >= 8) {
        fail(new Error("Research progress connection was lost. Reopen the saved session when the backend is available."));
        return;
      }
      retry = window.setTimeout(connect, Math.min(1500 * failures, 5000));
    }
    function connect() {
      if (settled || signal.aborted) return;
      close();
      const current = new EventSource(`${sessionPath(id)}/events`);
      stream = current;
      current.onopen = () => { if (stream === current) onConnection(true); };
      current.onerror = () => { if (stream === current) reconnect(); };
      current.addEventListener("progress", (event) => {
        if (stream !== current || settled) return;
        let summary: SessionSummary;
        try { summary = JSON.parse((event as MessageEvent<string>).data); }
        catch { reconnect(); return; }
        if (summary.session_id !== id) { reconnect(); return; }
        if (summary.status === "running" && summary.revision > lastRevision) failures = 0;
        lastRevision = Math.max(lastRevision, summary.revision);
        onProgress(summary);
        if (summary.status !== "running") {
          close();
          getSession(id, signal).then(finish, reconnect);
        }
      });
    }
    if (signal.aborted) { abort(); return; }
    signal.addEventListener("abort", abort, { once: true });
    connect();
  });
}

export function safePdfUrl(raw: string): string | undefined {
  try {
    const url = new URL(raw);
    return (url.protocol === "https:" || url.protocol === "http:") && !url.username && !url.password
      ? url.href : undefined;
  } catch {
    return undefined;
  }
}
