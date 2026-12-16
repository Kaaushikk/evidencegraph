"""Measure claim-verification verdicts over pinned passages and labeled claims."""

import argparse
import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from backend.answers.models import CitedClaim, DraftAnswer, EvidenceQuote, SourceRecord
from backend.answers.provider import create_generator
from backend.answers.service import validate_draft
from backend.answers.support import check_support
from backend.answers.verification import verify_and_filter
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.index import load_snapshot


class Case(BaseModel):
    id: str
    question: str
    claim: str
    expected: Literal["supported", "contradicted", "insufficient_evidence"]
    rationale: str
    document_id: str
    page_number: int
    passage_id: str
    quote_start: int
    quote_end: int


class Suite(BaseModel):
    corpus_id: str
    cases: list[Case] = Field(min_length=1)


def prepare_batches(suite, passages):
    batches = []
    for offset in range(0, len(suite.cases), 6):
        cases = suite.cases[offset : offset + 6]
        sources = {}
        claims = []
        for case in cases:
            passage = passages[case.passage_id]
            if (case.document_id, case.page_number) != (passage.document_id, passage.page_number):
                raise ValueError(f"Incorrect source identity: {case.id}")
            if not passage.char_start <= case.quote_start < case.quote_end <= passage.char_end:
                raise ValueError(f"Quote outside pinned passage: {case.id}")
            source_id = f"S{len(sources) + 1}"
            if passage.passage_id not in sources:
                sources[passage.passage_id] = SourceRecord(
                    **passage.model_dump(),
                    source_id=source_id,
                    window_id=passage.passage_id,
                    token_count=0,
                    score=0.0,
                )
            quote = passage.text[
                case.quote_start - passage.char_start : case.quote_end - passage.char_start
            ]
            claims.append(
                CitedClaim(
                    text=case.claim,
                    evidence=[
                        EvidenceQuote(source_id=sources[passage.passage_id].source_id, quote=quote)
                    ],
                )
            )
        draft = DraftAnswer(status="answered", claims=claims, limitations=[])
        source_records = list(sources.values())
        validate_draft(draft, source_records)
        batches.append((cases, draft, source_records))
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("evaluations/claim-support-cases.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/claim-support-evaluation.json"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    data = args.cases.read_bytes()
    suite = Suite.model_validate_json(data)
    settings = Settings()
    corpus_id, loaded = load_snapshot(settings.corpus_dir)
    if corpus_id != suite.corpus_id or len({case.id for case in suite.cases}) != len(suite.cases):
        parser.error("Corpus mismatch or duplicate case IDs")
    batches = prepare_batches(suite, {p.passage_id: p for p in loaded})
    if args.validate_only:
        print(f"Validated {len(suite.cases)} cases against the pinned corpus")
        return

    rows, calls = [], []
    catalog = {passage.document_id for passage in loaded}
    generator = create_generator(settings)
    try:
        for cases, draft, sources in batches:
            filtered, attribution, _ = verify_and_filter(draft, sources, method_catalog=catalog)
            _, report, usage, call_count = check_support(filtered, sources, attribution, generator)
            calls.append(
                {
                    "status": report.status,
                    "model": report.model,
                    "calls": call_count,
                    "usage": usage.model_dump(),
                }
            )
            for case, assessment in zip(cases, report.assessments, strict=True):
                rows.append(
                    {"id": case.id, "expected": case.expected, "observed": assessment.verdict}
                )
            print(f"{cases[0].id}: {report.status}", flush=True)
    finally:
        generator.close()
    supported = [row for row in rows if row["expected"] == "supported"]
    unsupported = [row for row in rows if row["expected"] != "supported"]
    counts = {
        "cases": len(rows),
        "exact_verdicts": sum(row["expected"] == row["observed"] for row in rows),
        "supported_cases": len(supported),
        "supported_retained": sum(row["observed"] == "supported" for row in supported),
        "unsupported_cases": len(unsupported),
        "unsupported_retained": sum(row["observed"] == "supported" for row in unsupported),
        "unassessed": sum(row["observed"] == "unassessed" for row in rows),
    }
    args.output.write_text(
        json_text(
            {
                "scope": "Fixed claims against pinned passages with assistant-authored labels.",
                "corpus_id": corpus_id,
                "case_file_sha256": hashlib.sha256(data).hexdigest(),
                "summary": counts,
                "batches": calls,
                "cases": rows,
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(counts)
    if counts["unassessed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
