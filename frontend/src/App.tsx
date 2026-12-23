import { useEffect, useRef, useState, type FormEvent } from "react";
import { askResearch, checkBackend, QUESTION_LIMIT, safePdfUrl, type ResearchResult } from "./api";
import ActionTrace from "./ActionTrace";
import EvidencePanel from "./EvidencePanel";

type Health = "checking" | "ready" | "unavailable";
type Run =
  | { kind: "idle" }
  | { kind: "running"; question: string; startedAt: number }
  | { kind: "complete"; question: string; result: ResearchResult }
  | { kind: "failed"; question: string; message: string };

const EXAMPLES = [
  { label: "Compare two agents", question: "How do ReAct and Reflexion differ in their use of feedback?" },
  { label: "Explore retrieval strategies", question: "How does Adaptive-RAG choose when to use retrieval?" },
  { label: "Investigate context length", question: "What does Lost in the Middle report about where evidence appears in long contexts?" },
];

function Citation({ id, result, onInspect }: { id: string; result: ResearchResult; onInspect: (id: string) => void }) {
  const source = result.sources.find((entry) => entry.source_id === id);
  return source ? (
    <button type="button" className="citation" onClick={() => onInspect(id)} aria-label={`Inspect citation ${id}`} title={`${source.title}, page ${source.page_number}`}>
      {id}
    </button>
  ) : <span className="citation">{id}</span>;
}

function Answer({ result }: { result: ResearchResult }) {
  const [view, setView] = useState<"answer" | "evidence" | "trace">("answer");
  const [selectedSource, setSelectedSource] = useState<string | null>(null);
  const { answer, state, sources } = result;
  const citedIds = new Set(answer.claims.flatMap((claim) => claim.evidence.map((ref) => ref.source_id)));
  const citedSources = sources.filter((source) => citedIds.has(source.source_id));
  const answered = answer.status === "answered";

  function inspectSource(id: string) {
    setSelectedSource(id);
    setView("evidence");
  }

  return (
    <>
      <div className="answer-summary">
        <span className={`status-label ${answered ? "success" : "warning"}`}>
          <span className="status-dot" />{answered ? "Cited answer" : "Insufficient evidence"}
        </span>
        {answered && state.answer?.citation_validation === "references_and_quotes_checked" &&
          <span className="subtle">Citation text checked</span>}
      </div>
      <h2 className="answered-question">{state.question}</h2>
      <div className="result-navigation" role="group" aria-label="Research result views">
        <button type="button" aria-pressed={view === "answer"} onClick={() => setView("answer")}>Answer</button>
        <button type="button" aria-pressed={view === "evidence"} onClick={() => { setSelectedSource(null); setView("evidence"); }}>Evidence <span>{sources.length}</span></button>
        <button type="button" aria-pressed={view === "trace"} onClick={() => setView("trace")}>Action trace <span>{state.retrieval_rounds} rounds</span></button>
      </div>
      {view === "evidence" && <EvidencePanel key={selectedSource ?? "all-sources"} result={result} selectedId={selectedSource} />}
      {view === "trace" && <ActionTrace result={result} onInspect={inspectSource} />}
      {view === "answer" && <>
      {answered ? (
        <div className="claims">
          {answer.claims.map((claim, index) => (
            <p key={index}>
              {claim.text}{" "}
              {[...new Set(claim.evidence.map((ref) => ref.source_id))].map((id) => (
                <Citation key={id} id={id} result={result} onInspect={inspectSource} />
              ))}
            </p>
          ))}
        </div>
      ) : (
        <p className="abstention">The available evidence did not establish a supported answer to this question.</p>
      )}
      {answer.limitations.length > 0 && (
        <section className="limitations" aria-label="Answer limitations">
          <h3>Evidence gaps</h3>
          <ul>{answer.limitations.map((limitation, index) => <li key={index}>{limitation}</li>)}</ul>
        </section>
      )}
      {citedSources.length > 0 && (
        <section className="references" aria-label="Cited sources">
          <h3>Cited sources <span className="count">{citedSources.length}</span></h3>
          <ul>
            {citedSources.map((source) => {
              const url = safePdfUrl(source.pdf_url);
              return (
                <li key={source.source_id}>
                  <button type="button" className="reference-id source-jump" aria-label={`Inspect source ${source.source_id}`} onClick={() => inspectSource(source.source_id)}>{source.source_id}</button>
                  <div>
                    {url ? <a href={url} target="_blank" rel="noreferrer">{source.title} <span aria-hidden="true">↗</span></a> : <span>{source.title}</span>}
                    <span className="page">Page {source.page_number}</span>
                  </div>
                </li>
              );
            })}
          </ul>
        </section>
      )}
      <dl className="run-metrics" aria-label="Run statistics">
        <div><dt>Searches</dt><dd>{state.search_calls}</dd></div>
        <div><dt>Model calls</dt><dd>{state.model_calls}</dd></div>
        <div><dt>Research time</dt><dd>{state.elapsed_seconds.toFixed(1)}s</dd></div>
      </dl>
      </>}
    </>
  );
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [run, setRun] = useState<Run>({ kind: "idle" });
  const [elapsed, setElapsed] = useState(0);
  const [health, setHealth] = useState<Health>("checking");
  const [healthCheck, setHealthCheck] = useState(0);
  const activeRequest = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    setHealth("checking");
    checkBackend(AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]))
      .then((ready) => { if (!controller.signal.aborted) setHealth(ready ? "ready" : "unavailable"); })
      .catch(() => { if (!controller.signal.aborted) setHealth("unavailable"); });
    return () => controller.abort();
  }, [healthCheck]);

  useEffect(() => () => activeRequest.current?.abort(), []);

  useEffect(() => {
    if (run.kind !== "running") return;
    const tick = () => setElapsed(Math.floor((Date.now() - run.startedAt) / 1000));
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [run]);

  async function submitQuestion(value: string) {
    const submitted = value.trim();
    if (!submitted || submitted.length > QUESTION_LIMIT || activeRequest.current) return;
    const controller = new AbortController();
    activeRequest.current = controller;
    setElapsed(0);
    setRun({ kind: "running", question: submitted, startedAt: Date.now() });
    try {
      const result = await askResearch(submitted, controller.signal);
      if (!controller.signal.aborted) setRun({ kind: "complete", question: submitted, result });
    } catch (error) {
      if (controller.signal.aborted) return;
      let message = "The research request could not be completed.";
      if (error instanceof DOMException && error.name === "TimeoutError") {
        message = "The request timed out. Try a more focused question or submit it again.";
      } else if (error instanceof TypeError) {
        message = "Could not connect to the research API. Check that the backend is running.";
      } else if (error instanceof Error) {
        message = error.message;
      }
      setRun({ kind: "failed", question: submitted, message });
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitQuestion(question);
  }

  const running = run.kind === "running";
  const canSubmit = question.trim().length > 0 && question.length <= QUESTION_LIMIT && !running;
  const healthLabel = health === "ready" ? "Backend ready" : health === "checking" ? "Checking backend" : "Backend unavailable";
  const runLabel = run.kind === "idle" ? "Ready" : running ? "Researching" : run.kind === "failed" ? "Request failed" : run.result.answer.status === "answered" ? "Completed" : "Evidence gap";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
          <span>Evidence<span className="brand-accent">Graph</span></span>
        </div>
        <button className="health-status" onClick={() => setHealthCheck((value) => value + 1)} aria-label={`${healthLabel}. Check backend again`}>
          <span className={`health-dot ${health}`} aria-hidden="true" />{healthLabel}<span aria-hidden="true" className="refresh">↻</span>
        </button>
      </header>

      <main className="workspace">
        <div className="workspace-heading">
          <div><h1>Research workspace</h1><p>Ask questions about AI research and explore answers grounded in the paper collection.</p></div>
          <span className="mode-label"><span className="mode-icon" aria-hidden="true">✳</span> Adaptive research</span>
        </div>

        <div className="workspace-grid">
          <aside className="question-panel">
            <form onSubmit={handleSubmit}>
              <label className="panel-title" htmlFor="question">Research question</label>
              <p className="field-help" id="question-help">Ask about a method, compare findings, or explore a reported result.</p>
              <textarea id="question" ref={inputRef} value={question} maxLength={QUESTION_LIMIT} rows={7}
                placeholder="How does Reflexion use feedback to improve future attempts?"
                aria-describedby="question-help question-count"
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                    event.preventDefault();
                    event.currentTarget.form?.requestSubmit();
                  }
                }} />
              <div className="field-footer"><span id="question-count">{question.length}/{QUESTION_LIMIT}</span><span>Ctrl + Enter</span></div>
              <button className="primary-button" type="submit" disabled={!canSubmit}>
                {running ? <><span className="spinner small" aria-hidden="true" /> Researching</> : <>Run research <span aria-hidden="true">→</span></>}
              </button>
            </form>
            <div className="examples">
              <h2>Try a question</h2>
              {EXAMPLES.map((example) => (
                <button key={example.label} className="example-button" type="button" onClick={() => { setQuestion(example.question); inputRef.current?.focus(); }}>
                  <span>{example.label}</span><span aria-hidden="true">↗</span>
                </button>
              ))}
            </div>
            <div className="research-note"><span className="note-dot" aria-hidden="true" /><p>The agent retrieves passages, checks citations, and reports evidence gaps when it cannot establish an answer.</p></div>
          </aside>

          <section className="answer-panel" aria-label="Research answer" aria-busy={running}>
            <header className="answer-panel-header">
              <h2>Research answer</h2>
              <span role="status" className={`run-status ${run.kind}`}><span className="status-dot" />{runLabel}</span>
            </header>
            <div className="answer-body">
              {run.kind === "idle" && (
                <div className="empty-state">
                  <div className="empty-icon" aria-hidden="true"><span /><span /><span /><i /></div>
                  <h2>Start with a question</h2>
                  <p>Your cited answer and the sources used to establish it will appear here.</p>
                </div>
              )}
              {running && (
                <div className="empty-state running-state" aria-live="polite">
                  <span className="spinner large" aria-hidden="true" />
                  <h2>Research in progress</h2>
                  <p>{run.question}</p>
                  <span className="elapsed">Elapsed {Math.floor(elapsed / 60).toString().padStart(2, "0")}:{(elapsed % 60).toString().padStart(2, "0")}</span>
                  <p className="subtle">Waiting for the research API to return its answer.</p>
                </div>
              )}
              {run.kind === "complete" && <Answer result={run.result} />}
              {run.kind === "failed" && (
                <div className="empty-state failed-state" role="alert">
                  <div className="error-icon" aria-hidden="true">!</div>
                  <h2>Research could not finish</h2>
                  <p>{run.message}</p>
                  <button className="secondary-button" onClick={() => { setQuestion(run.question); void submitQuestion(run.question); }}>Try again</button>
                </div>
              )}
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
