"""Repeat the separate recovered-page question comparison using local inference."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

from backend.agents.workflow import ResearchResult
from backend.answers.provider import create_generator
from backend.answers.service import validate_draft
from backend.config import Settings
from backend.main import create_app
from evaluations.grade_finalized_answers import PROMPT, PairGrade
from evaluations.run_ocr_adaptive import read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--questions", type=Path, default=Path("docs/ocr-recovered-page-diagnostics.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    questions = read(args.questions)["cases"]
    # The published report contains a keyed question set. The diagnostic itself
    # supplies no reference points to either answer generator.
    cases = [{"id": key, **value} for key, value in questions.items()]
    if args.output.exists():
        raise ValueError("Use a new diagnostic output path")
    results = {"cases": {}}
    for variant in ("native", "supplemental"):
        supplemental = variant == "supplemental"
        settings = Settings(
            generation_provider="ollama",
            generation_timeout_seconds=120,
            corpus_dir=args.root / ("table-corpus" if supplemental else "native-corpus"),
            retrieval_dir=args.root / ("table-index" if supplemental else "native-index"),
            ocr_reference_corpus_dir=args.root / "native-corpus" if supplemental else None,
            ocr_reference_retrieval_dir=args.root / "native-index" if supplemental else None,
            ocr_supplemental_context=supplemental,
        )
        with TestClient(create_app(settings)) as client:
            for case in cases:
                start = perf_counter()
                response = client.post(
                    "/research/answer",
                    json={
                        "question": case["question"],
                        "focus_papers": True,
                        "expand_parent": True,
                    },
                )
                response.raise_for_status()
                result = ResearchResult.model_validate(response.json())
                validate_draft(result.answer, result.sources)
                sources = {source.source_id: source for source in result.sources}
                ocr_citations = sum(
                    bool(sources[ref.source_id].ocr_recovered)
                    for claim in result.answer.claims
                    for ref in claim.evidence
                )
                results["cases"].setdefault(case["id"], {})[variant] = {
                    "seconds": perf_counter() - start,
                    "ocr_citations": ocr_citations,
                    "result": result.model_dump(mode="json"),
                }
                save(args.output, results)
                print(variant, case["id"], result.answer.status, flush=True)
    generator = create_generator(
        Settings(
            generation_provider="ollama", generation_timeout_seconds=120, ollama_thinking=False
        )
    )
    try:
        for index, case in enumerate(cases):
            row = results["cases"][case["id"]]
            variants = ("native", "supplemental") if index % 2 == 0 else ("supplemental", "native")
            slots = dict(zip("AB", variants, strict=True))
            answers = {slot: row[variant]["result"]["answer"] for slot, variant in slots.items()}
            points = dict(enumerate(case["reference_points"], 1))
            grades, _, _ = generator.generate_structured(
                PROMPT,
                json.dumps(
                    {"question": case["question"], "reference_points": points, "answers": answers},
                    ensure_ascii=False,
                ),
                PairGrade,
            )
            row["grades"] = {variant: grades.model_dump()[slot] for slot, variant in slots.items()}
            for variant in variants:
                if row[variant]["result"]["answer"]["status"] != "answered":
                    row["grades"][variant] = {"supported_points": [], "unsupported_claim": False}
            save(args.output, results)
            print("Graded", case["id"], row["grades"], flush=True)
    finally:
        generator.close()


if __name__ == "__main__":
    main()
