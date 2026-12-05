from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evaluations.development_support import (
    DevelopmentCase,
    DevelopmentSet,
    EvidenceReference,
    covers_reference,
    score_case,
    summarize,
    validate_labels,
)


def hit(start=10, end=100, document="paper", passage="p1"):
    return SimpleNamespace(
        passage_id=passage, document_id=document, page_number=2, char_start=start, char_end=end
    )


def case():
    return DevelopmentCase(
        id="q1",
        category="single_document",
        question="question",
        expected_status="answered",
        reference_points=["point"],
        families=["family"],
        evidence_groups=[
            {
                "id": "fact",
                "description": "point",
                "alternatives": [
                    {
                        "passage_id": "p1",
                        "document_id": "paper",
                        "page_number": 2,
                        "char_start": 20,
                        "char_end": 80,
                    }
                ],
            }
        ],
    )


def dataset(cases=None):
    return DevelopmentSet(
        version="v1",
        split="development",
        corpus_id="corpus",
        annotation_review="assistant",
        annotation_notes="not independent",
        cases=cases or [case()],
    )


def test_coverage_requires_the_entire_annotated_span():
    ref = case().evidence_groups[0].alternatives[0]
    assert covers_reference(hit(), ref)
    assert not covers_reference(hit(end=50), ref)
    assert not covers_reference(hit(start=30), ref)
    assert not covers_reference(hit(document="wrong"), ref)
    # Overlapping ingestion passages can contain the same absolute page span.
    assert covers_reference(hit(passage="overlapping-parent"), ref)


def test_right_paper_without_supporting_span_does_not_count_as_evidence():
    score = score_case(case(), [hit(start=90, end=100)])
    assert score["paper_coverage"] == 1
    assert score["evidence_coverage"] == 0


def test_duplicate_hits_do_not_inflate_group_coverage():
    score = score_case(case(), [hit(), hit()])
    assert score["covered_groups"] == ["fact"]
    assert score["evidence_coverage"] == 1


def test_unanswerable_retrieval_is_not_misreported_as_abstention():
    unknown = DevelopmentCase(
        id="u",
        category="unanswerable",
        question="unknown",
        expected_status="insufficient_evidence",
        reference_points=["not in corpus"],
        families=["u"],
        evidence_groups=[],
    )
    score = score_case(unknown, [hit()])
    assert score["retrieval_scored"] is False
    result = summarize([{"score": score_case(case(), [hit()])}, {"score": score}])
    assert result["answerable_questions"] == 1
    assert result["unanswerable_questions_not_scored"] == 1


def test_validation_rejects_wrong_corpus_missing_passages_and_impossible_windows():
    labels = dataset()
    with pytest.raises(ValueError, match="corpus"):
        validate_labels(labels, "wrong", [hit()])
    with pytest.raises(ValueError, match="reference"):
        validate_labels(labels, "corpus", [hit(passage="missing")])
    with pytest.raises(ValueError, match="No indexed window"):
        validate_labels(labels, "corpus", [hit()], [hit(end=50)])
    validate_labels(labels, "corpus", [hit()], [hit()])


def test_invalid_annotation_span_is_rejected():
    invalid = case()
    invalid.evidence_groups[0].alternatives[0].char_end = 15
    with pytest.raises(ValueError, match="reference"):
        validate_labels(dataset([invalid]), "corpus", [hit()])


def test_duplicate_case_ids_are_rejected():
    with pytest.raises(ValidationError, match="Duplicate"):
        dataset([case(), case()])


def test_inconsistent_answerability_is_rejected():
    values = case().model_dump()
    values["category"] = "unanswerable"
    with pytest.raises(ValidationError):
        DevelopmentCase.model_validate(values)
    values["category"] = "multi_document"
    with pytest.raises(ValidationError, match="two documents"):
        DevelopmentCase.model_validate(values)


def test_alternative_evidence_is_counted_once():
    value = case()
    value.evidence_groups[0].alternatives.append(
        EvidenceReference(
            passage_id="p2", document_id="paper", page_number=2, char_start=20, char_end=80
        )
    )
    assert score_case(value, [hit(passage="p2")])["all_groups_covered"]
