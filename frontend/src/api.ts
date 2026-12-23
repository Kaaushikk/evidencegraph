export interface EvidenceQuote {
  source_id: string;
  quote: string;
}

export interface Claim {
  text: string;
  evidence: EvidenceQuote[];
}

export interface Source {
  source_id: string;
  title: string;
  document_id: string;
  page_number: number;
  pdf_url: string;
}

export interface ResearchResult {
  state: {
    run_id: string;
    question: string;
    status: "completed";
    search_calls: number;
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
