import type { ResearchResult, RetrievalStop, SearchHit, ToolRecord, TraceEvent } from "./api";
import { PassageText } from "./PassageText";

const STOP_LABELS: Record<RetrievalStop, string> = {
  coverage_reached: "Provisional retrieval coverage reached",
  round_limit: "Search round limit reached",
  search_limit: "Search call limit reached",
  tool_limit: "Tool call limit reached",
  time_limit: "Time limit reached",
  no_new_queries: "No new search queries remain",
};

const TOOL_LABELS = {
  hybrid_search: "Hybrid search",
  keyword_search: "Keyword search",
  semantic_search: "Semantic search",
  fetch_passage: "Fetch passage",
};

const COVERAGE_LABELS = {
  not_searched: "Not searched",
  search_failed: "Search failed",
  no_hits: "No hits",
  weak_match: "Weak match",
  candidate_found: "Candidate found",
};

function duration(seconds: number) {
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(2)} s`;
}

function RetrievedHit({ hit, rank, sources, onInspect }: { hit: SearchHit; rank: number; sources: ResearchResult["sources"]; onInspect: (id: string) => void }) {
  const source = sources.find((item) => item.passage_id === hit.passage_id);
  return (
    <details className="retrieved-hit">
      <summary>
        <span className="rank">{rank}</span>
        <span className="hit-title"><strong>{hit.title}</strong><span>Page {hit.page_number} · {hit.score_type.toUpperCase()} {hit.score.toFixed(4)}</span></span>
        {source && <span className="hit-context">{source.source_id}</span>}
      </summary>
      <div className="hit-details">
        {source && <button type="button" className="inspect-link" onClick={() => onInspect(source.source_id)}>Inspect answer context {source.source_id} →</button>}
        <PassageText passage={hit} />
      </div>
    </details>
  );
}

function ToolCard({ record, result, onInspect }: { record: ToolRecord; result: ResearchResult; onInspect: (id: string) => void }) {
  const { call, status, search_result: search, passage_result: fetched } = record;
  const args = call.arguments;
  return (
    <article className="tool-card" aria-label={`${TOOL_LABELS[call.tool]} tool call`}>
      <div className="tool-card-header">
        <div className="tool-name"><strong>{TOOL_LABELS[call.tool]}</strong>{record.subquestion_id && <span className="tool-subquestion">{record.subquestion_id.toUpperCase()}</span>}</div>
        <span className={`tool-status ${status}`}><span className="status-dot" />{status === "ok" ? "Success" : "Failed"} · {duration(record.elapsed_seconds)}</span>
      </div>
      {"query" in args ? (
        <>
          <p className="tool-query">{args.query}</p>
          <p className="tool-filters">{args.document_id ? `Paper: ${args.document_id}` : "All papers"}{args.max_page ? ` · Pages 1–${args.max_page}` : ""} · Requested {args.top_k} results</p>
        </>
      ) : <p className="tool-query">{args.passage_id}</p>}
      {record.error && <p className="tool-error" role="alert">{record.error.message} ({record.error.code}, HTTP {record.error.http_status})</p>}
      {search && (
        <details className="tool-results">
          <summary>Inspect {search.hits.length} retrieved {search.hits.length === 1 ? "passage" : "passages"}</summary>
          {search.hits.length === 0 ? <p className="subtle">This search returned no passages.</p> : search.hits.map((hit, index) => (
            <RetrievedHit key={`${hit.window_id}-${index}`} hit={hit} rank={index + 1} sources={result.sources} onInspect={onInspect} />
          ))}
          {Boolean(search.supplemental_hits?.length) && <p className="subtle">Supplemental OCR candidates</p>}
          {search.supplemental_hits?.map((hit, index) => (
            <RetrievedHit key={`ocr-${hit.window_id}-${index}`} hit={hit} rank={index + 1} sources={result.sources} onInspect={onInspect} />
          ))}
        </details>
      )}
      {fetched && (
        <details className="tool-results"><summary>Inspect fetched original passage</summary><PassageText passage={fetched.passage} /></details>
      )}
    </article>
  );
}

function eventLabel(event: TraceEvent) {
  if (event.node === "initialize") return "Initialize run";
  if (event.node === "plan") return event.outcome === "blocked" ? "Planning blocked" : "Plan research";
  if (event.node === "synthesize") return event.detail === "answered" ? "Cited answer produced" : "Answer withheld";
  if (event.node === "retrieve" && event.outcome === "stopped") return "Retrieval stopped";
  return event.detail;
}

export default function ActionTrace({ result, onInspect }: { result: ResearchResult; onInspect: (id: string) => void }) {
  const { state, evidence_support: support } = result;
  const byId = new Map(state.tool_history.map((record) => [record.call_id, record]));
  const coverage = new Map(state.evidence_assessment?.coverage.map((entry) => [entry.subquestion_id, entry.status]));
  const stop = state.retrieval_stop_reason;

  return (
    <section className="action-trace" aria-label="Research action trace">
      <div className="section-heading">
        <div><h3>Research action trace</h3><p>Review the recorded plan, search rounds, tool results, and stopping decision.</p></div>
        <span className="evidence-tag">{state.retrieval_rounds} {state.retrieval_rounds === 1 ? "round" : "rounds"}</span>
      </div>
      <dl className="trace-summary">
        <div><dt>Search calls</dt><dd>{state.search_calls}</dd></div>
        <div><dt>Tool calls</dt><dd>{state.tool_history.length}</dd></div>
        <div><dt>Stopping decision</dt><dd>{stop ? STOP_LABELS[stop] : "No stop reason recorded"}</dd></div>
      </dl>
      {state.research_plan && (
        <section className="plan-card" aria-label="Research plan">
          <h4>Planned subquestions</h4>
          <ol>{state.research_plan.subquestions.map((sub) => {
            const status = coverage.get(sub.id);
            return (
              <li key={sub.id}>
                <div className="subquestion-heading"><span className="reference-id">{sub.id.toUpperCase()}</span><strong>{sub.question}</strong></div>
                <span className="subtle">Preferred retrieval: {sub.mode}</span>
                <details className="planned-queries"><summary>Planned queries ({sub.queries.length})</summary><ul>{sub.queries.map((query) => <li key={query}>{query}</li>)}</ul></details>
                {status && <span className={`coverage-label ${status === "candidate_found" ? "candidate" : "gap"}`}>{COVERAGE_LABELS[status]}</span>}
              </li>
            );
          })}</ol>
          {state.evidence_assessment && <p className="subtle coverage-note">Coverage is a provisional retrieval assessment. Claim support is checked separately.</p>}
        </section>
      )}
      {state.trace.length === 0 ? <p className="empty-notice">No action trace was returned for this run.</p> : (
        <ol className="timeline" aria-label="Recorded research events">
          {state.trace.map((event, index) => {
            const tool = event.call_id ? byId.get(event.call_id) : undefined;
            const round = event.node === "retrieve" && event.outcome !== "stopped";
            return (
              <li key={`${event.call_id ?? event.node}-${index}`} className={`timeline-row ${tool ? "tool-event" : round ? "round-event" : ""}`}>
                <span className={`timeline-marker ${event.outcome}`} aria-hidden="true" />
                {tool ? <ToolCard record={tool} result={result} onInspect={onInspect} /> : (
                  <div className="event-content">
                    <strong>{eventLabel(event)}</strong>
                    {!round && <p>{event.node === "retrieve" && event.outcome === "stopped" && stop ? STOP_LABELS[stop] : event.detail}</p>}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      )}
      {support && (
        <section className="support-summary" aria-label="Claim support assessment">
          <h4>Claim support assessment</h4>
          <p>{support.status === "completed" ? "Completed" : support.status.replaceAll("_", " ")} · {support.retained_claim_indices.length} of {support.assessments.length} original claims retained{support.repair_attempted ? " · Repair attempted" : ""}.</p>
        </section>
      )}
    </section>
  );
}
