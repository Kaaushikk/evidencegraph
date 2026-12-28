import { safePdfUrl, type Passage } from "./api";

export function PdfLink({ passage }: { passage: Passage }) {
  const url = safePdfUrl(passage.pdf_url);
  return url ? (
    <a className="paper-link" href={url} target="_blank" rel="noreferrer">
      Open PDF · page {passage.page_number} <span aria-hidden="true">↗</span>
    </a>
  ) : <span className="subtle">Page {passage.page_number}</span>;
}

export function PassageText({ passage, quotes = [] }: { passage: Passage; quotes?: string[] }) {
  const terms = [...new Set(quotes.filter((quote) => quote && passage.text.includes(quote)))].sort((a, b) => b.length - a.length);
  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const parts = escaped.length ? passage.text.split(new RegExp(`(${escaped.join("|")})`, "g")) : [passage.text];
  return (
    <div className="passage-view">
      <div className="passage-meta">
        <span>Page {passage.page_number} · characters {passage.char_start}–{passage.char_end}{passage.ocr_recovered ? " · OCR text" : ""}</span>
        <PdfLink passage={passage} />
      </div>
      <p className="passage-text">{parts.map((text, index) => index % 2 ? <mark key={index}>{text}</mark> : text)}</p>
      <details className="provenance-detail">
        <summary>Passage identifier</summary><code>{passage.passage_id}</code>
      </details>
    </div>
  );
}
