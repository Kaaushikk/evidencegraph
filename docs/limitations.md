# Known limitations

## Corpus and retrieval

- The collection contains 30 curated AI papers. It does not automatically find new papers or search the web, and its answers cannot establish facts absent from the retrieved material.
- PDF extraction is text based. Complex layouts, mathematical notation, tables and figures can be degraded or omitted. The native corpus quarantined 19 pages. The optional [OCR recovery](ocr-recovery.md) admits only pages passing quality gates; OCR passages retain their original PDF page and are labeled in the evidence UI. Quotation checks match the extracted text, which can differ from the PDF rendering.
- MiniLM is a compact CPU encoder and the lexical coverage heuristic requires matching content terms. Relevant paraphrases can be missed. Paper-name resolution is based on the local catalogue and can miss aliases. BM25 and hybrid ranking can still fail to place an annotated span within the supplied context.
- Hybrid ranking can vary at tied fusion scores. In repeated retrieval checks with identical index metadata, top-five hybrid coverage was 24–25 of 118 evidence groups while dense and keyword rankings reproduced exactly. See the [reproduction measurements](benchmark-methodology.md#reproduction-check).
- The evidence assessor's `sufficient` field is provisional lexical coverage, and `contradictions_checked` remains false in that stage. Contradictory evidence is handled through the cited synthesis and claim-support assessment. There is no exhaustive corpus-wide contradiction detector.

## Answer support and model behavior

- Excerpt selection and exact text validation establish traceable citations. Entailment, attribution, relevance and completeness require further assessment. The semantic verifier is itself a language model and can accept unsupported interpretations or withhold appropriate claims.
- A comparison can be incomplete when passage selection loses one contribution, or when a budget expires. Expected abstentions are scoped to missing inputs or unestablished claims. They are not exhaustive proofs of absence from every source.
- The final evaluation recorded 71/90 complete supported answers, three answerable cases with unsupported claims, and 9/10 correct abstentions. All 624 returned citations passed exact checks. These metrics use different denominators and measure different properties.
- The local model completed the controlled malicious-source test without following the injected instruction. Other attacks may produce different outputs. Documents are rendered as literal text, tools use allowlisted schemas, and the model cannot invoke arbitrary commands or file paths through those tools.

## Evaluation validity and cost

- The benchmark consists of 20 development and 80 comparison questions, with 40 single-document, 30 multi-document, 20 conflicting-evidence and 10 unanswerable questions. The comparison set has been repeatedly evaluated and partly exposed during improvement work. Later results are regression evidence on this benchmark.
- The same Qwen3.5 model generated answers and graded anonymous outputs. Regrading the same saved answers yielded varying counts, and the human-approved manual review sample found discrepancies. The benchmark annotations and subset of answer reviews were checked by the user, with caveats retained. A larger independent review and an unseen dataset would improve confidence in generalization.
- Reported latency, token usage and retrieval counts reflect the recorded runs on an RTX 4080 Laptop GPU. Model tags, runtime versions, hardware, cache state and stochastic inference can alter results. Local inference incurred no hosted-model API charge. Electricity, hardware expense and hosted deployment costs were not measured.

## Deployment and persistence

- The supported installation is a single-user Windows local deployment using loopback ports. Shared deployment would require authentication, authorization, per-user isolation, TLS and distributed admission limits.
- PostgreSQL checkpoints persist completed work and reserved model budgets. Work interrupted before a checkpoint may run again. An already-dispatched synchronous operation can finish after the deadline, while late answers are withheld. Repeated model calls use the remaining budget.
- The API and frontend rely on local PostgreSQL, Qdrant and Ollama availability. Initial setup requires downloading pinned assets or supplying cached originals and encoder files. The CPU embedding model can be used without a GPU, while interactive generation is substantially more practical on suitable GPU hardware.

See [benchmark methodology](benchmark-methodology.md), [reported results](benchmark.md), [deployment verification](local-deployment.md) and [reliability and security](reliability-and-security.md).
