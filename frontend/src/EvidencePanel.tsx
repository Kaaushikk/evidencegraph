import { useEffect, useRef, useState } from "react";
import type { ResearchResult, Source } from "./api";
import { PassageText, PdfLink } from "./PassageText";

interface QuotedClaim {
  claimNumber: number;
  claimText: string;
  quote: string;
}

function quotesBySource(result: ResearchResult) {
  const quotes = new Map<string, QuotedClaim[]>();
  result.answer.claims.forEach((claim, index) => {
    claim.evidence.forEach((evidence) => {
      const entry = { claimNumber: index + 1, claimText: claim.text, quote: evidence.quote };
      quotes.set(evidence.source_id, [...(quotes.get(evidence.source_id) ?? []), entry]);
    });
  });
  return quotes;
}

function SourceCard({ source, quotes, selected }: { source: Source; quotes: QuotedClaim[]; selected: boolean }) {
  const card = useRef<HTMLElement>(null);
  const passage = source.context_passage ?? source;
  useEffect(() => {
    if (selected && card.current) {
      card.current.focus({ preventScroll: true });
      card.current.scrollIntoView({ block: "nearest" });
    }
  }, [selected]);

  return (
    <article className={`evidence-card ${selected ? "selected" : ""}`} ref={card} tabIndex={-1} aria-label={`Source ${source.source_id}, ${source.title}`}>
      <div className="evidence-card-header">
        <div className="evidence-heading">
          <span className="reference-id">{source.source_id}</span>
          <div><h3>{source.title}</h3><p className="subtle">Page {source.page_number} · arXiv {source.arxiv_id}</p></div>
        </div>
        <span className={`evidence-tag ${quotes.length ? "cited" : "context-only"}`}>{quotes.length ? "Cited" : "Context only"}</span>
      </div>
      <div className="source-links"><PdfLink passage={source} /><span className="subtle">{source.score_type.toUpperCase()} score {source.score.toFixed(4)}</span></div>
      {passage.ocr_recovered && <p className="context-label">OCR-recovered text · check the PDF for exact wording, symbols and table layout.</p>}
      {quotes.length > 0 ? (
        <div className="quote-list">
          {quotes.map((entry, index) => (
            <div className="quoted-claim" key={index}>
              <span className="quote-label">Answer claim {entry.claimNumber}</span>
              <blockquote>{entry.quote}</blockquote>
              <p>{entry.claimText}</p>
            </div>
          ))}
        </div>
      ) : <p className="context-label">This passage was included in the answer context.</p>}
      <details className="source-passage" open={selected ? true : undefined}>
        <summary>{source.context_passage ? "View original passage" : "View indexed search window"}</summary>
        <PassageText passage={passage} quotes={quotes.map((entry) => entry.quote)} />
      </details>
    </article>
  );
}

export default function EvidencePanel({ result, selectedId }: { result: ResearchResult; selectedId: string | null }) {
  const quotes = quotesBySource(result);
  const cited = result.sources.filter((source) => quotes.has(source.source_id));
  const [filter, setFilter] = useState<"cited" | "all">(cited.length && (!selectedId || quotes.has(selectedId)) ? "cited" : "all");
  const visible = filter === "cited" ? cited : result.sources;

  return (
    <section className="evidence-panel" aria-label="Evidence cards">
      <div className="section-heading">
        <div><h3>Evidence and sources</h3><p>Inspect the exact quotations and the passages supplied to the answer model.</p></div>
        <div className="filter-group" role="group" aria-label="Filter evidence">
          <button type="button" aria-pressed={filter === "cited"} onClick={() => setFilter("cited")}>Cited ({cited.length})</button>
          <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>All context ({result.sources.length})</button>
        </div>
      </div>
      {visible.length === 0 ? <p className="empty-notice">{filter === "cited" ? "No passages were cited in the final answer." : "No passages were supplied to the answer model."}</p> : (
        <div className="evidence-cards">
          {visible.map((source) => <SourceCard key={source.source_id} source={source} quotes={quotes.get(source.source_id) ?? []} selected={selectedId === source.source_id} />)}
        </div>
      )}
    </section>
  );
}
