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
  search_result: { mode: "dense" | "keyword" | "hybrid"; hits: SearchHit[] } | null;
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
const RESEARCH_TIMEOUT_MS = 205_000;

export async function checkBackend(signal: AbortSignal): Promise<boolean> {
  const response = await fetch("/api/health", { signal, cache: "no-store" });
  if (!response.ok) return false;
  const status: { status?: string } = await response.json();
  return status.status === "ready";
}

export async function askResearch(question: string, signal: AbortSignal): Promise<ResearchResult> {
  const timeout = AbortSignal.timeout(RESEARCH_TIMEOUT_MS);
  const response = await fetch("/api/research/answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      planner_mode: "model",
      expand_parent: true,
      focus_papers: true,
      limits: { max_wall_seconds: 180 },
    }),
    signal: AbortSignal.any([signal, timeout]),
  });

  if (!response.ok) {
    const body: { detail?: string | { message?: string } } = await response.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : body.detail?.message;
    throw new Error(detail || `Research request failed (HTTP ${response.status}).`);
  }

  const result: ResearchResult = await response.json();
  if (result.state?.status !== "completed" || !Array.isArray(result.answer?.claims) ||
      !Array.isArray(result.answer?.limitations) || !Array.isArray(result.sources) ||
      !Array.isArray(result.state.trace) || !Array.isArray(result.state.tool_history) ||
      !["answered", "insufficient_evidence"].includes(result.answer.status)) {
    throw new Error("The backend returned an incomplete research response.");
  }
  return result;
}

export function safePdfUrl(raw: string): string | undefined {
  try {
    const url = new URL(raw);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : undefined;
  } catch {
    return undefined;
  }
}
