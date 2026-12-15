"""Replay claim checks over a saved cited answer without regenerating the draft."""

import argparse
from pathlib import Path

from backend.answers.models import AnswerResponse, DraftAnswer
from backend.answers.provider import create_generator
from backend.answers.service import validate_draft
from backend.answers.support import check_support
from backend.answers.verification import verify_and_filter
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.retrieval.index import load_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", type=Path, help="Saved, unfiltered /ask response")
    parser.add_argument(
        "--output", type=Path, required=True, help="Write an audit without source text"
    )
    args = parser.parse_args()
    saved = AnswerResponse.model_validate_json(args.answer.read_bytes())
    settings = Settings()
    draft = DraftAnswer(status=saved.status, claims=saved.claims, limitations=saved.limitations)
    validate_draft(draft, saved.sources)
    if draft.status != "answered" or saved.claim_verification or saved.evidence_support:
        parser.error("Expected a non-abstaining, unfiltered baseline answer")
    corpus_id, passages = load_snapshot(settings.corpus_dir)
    if saved.corpus_id != corpus_id:
        parser.error("Saved answer corpus differs from the local snapshot")
    filtered, attribution, _ = verify_and_filter(
        draft, saved.sources, method_catalog={p.document_id for p in passages}
    )
    generator = create_generator(settings) if filtered.claims else None
    try:
        _, report, usage, calls = check_support(filtered, saved.sources, attribution, generator)
    finally:
        if generator is not None:
            generator.close()
    audit = {
        "corpus_id": corpus_id,
        "index_id": saved.index_id,
        "generation_calls": 0,
        "verification_calls": calls,
        "verification_usage": usage.model_dump(),
        "evidence_support": report.model_dump(),
    }
    # Explanations can contain free-form excerpts; keep the exported audit compact.
    for row in audit["evidence_support"]["assessments"]:
        row.pop("explanation")
    args.output.write_text(json_text(audit), encoding="utf-8", newline="\n")
    print(f"{report.status}: retained {report.retained_claim_indices}")
    if report.status in {"unavailable", "invalid_result"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
