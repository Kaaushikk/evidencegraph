"""Typed development labels and conservative evidence-window coverage metrics."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LabelModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceReference(LabelModel):
    passage_id: str
    document_id: str
    page_number: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)


class EvidenceGroup(LabelModel):
    id: str
    description: str
    alternatives: list[EvidenceReference] = Field(min_length=1)


class DevelopmentCase(LabelModel):
    id: str
    category: Literal["single_document", "multi_document", "conflicting_evidence", "unanswerable"]
    question: str = Field(min_length=1, max_length=1000)
    expected_status: Literal["answered", "insufficient_evidence"]
    reference_points: list[str] = Field(min_length=1)
    evidence_groups: list[EvidenceGroup]
    families: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_case(self):
        if self.category == "unanswerable":
            if self.expected_status != "insufficient_evidence" or self.evidence_groups:
                raise ValueError("Unanswerable cases must abstain and have no positive evidence")
        elif self.expected_status != "answered" or not self.evidence_groups:
            raise ValueError("Answerable cases require positive evidence")
        if len({group.id for group in self.evidence_groups}) != len(self.evidence_groups):
            raise ValueError("Duplicate evidence group IDs")
        if self.category == "multi_document":
            documents = {
                ref.document_id for group in self.evidence_groups for ref in group.alternatives
            }
            if len(documents) < 2:
                raise ValueError("Multi-document cases require at least two documents")
        if self.category == "conflicting_evidence" and len(self.evidence_groups) < 2:
            raise ValueError("Evidence reconciliation requires two or more evidence groups")
        return self


class DevelopmentSet(LabelModel):
    version: str
    split: Literal["development", "held_out"]
    corpus_id: str
    annotation_review: str
    annotation_notes: str
    cases: list[DevelopmentCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_cases(self):
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Duplicate case IDs")
        return self


def covers_reference(hit, reference: EvidenceReference) -> bool:
    return (
        hit.document_id == reference.document_id
        and hit.page_number == reference.page_number
        and hit.char_start <= reference.char_start < reference.char_end <= hit.char_end
    )


def validate_labels(dataset: DevelopmentSet, corpus_id: str, passages, indexed_windows=None):
    if dataset.corpus_id != corpus_id:
        raise ValueError("Dataset corpus does not match the active index")
    parents = {passage.passage_id: passage for passage in passages}
    for case in dataset.cases:
        for group in case.evidence_groups:
            for ref in group.alternatives:
                parent = parents.get(ref.passage_id)
                if parent is None or not covers_reference(parent, ref):
                    raise ValueError(f"Invalid evidence reference in {case.id}/{group.id}")
                if indexed_windows is not None and not any(
                    covers_reference(window, ref) for window in indexed_windows
                ):
                    raise ValueError(
                        f"No indexed window can cover {case.id}/{group.id}; revise the anchor"
                    )


def score_case(case: DevelopmentCase, hits) -> dict:
    if case.category == "unanswerable":
        return {
            "retrieval_scored": False,
            "reason": "Abstention requires answer evaluation",
            "returned_hits": len(hits),
        }
    covered = [
        group.id
        for group in case.evidence_groups
        if any(covers_reference(hit, ref) for hit in hits for ref in group.alternatives)
    ]
    expected_documents = {
        ref.document_id for group in case.evidence_groups for ref in group.alternatives
    }
    found_documents = {hit.document_id for hit in hits}
    return {
        "retrieval_scored": True,
        "covered_groups": covered,
        "missing_groups": [group.id for group in case.evidence_groups if group.id not in covered],
        "group_count": len(case.evidence_groups),
        "evidence_coverage": len(covered) / len(case.evidence_groups),
        "all_groups_covered": len(covered) == len(case.evidence_groups),
        "paper_coverage": len(expected_documents & found_documents) / len(expected_documents),
    }


def summarize(rows: list[dict]) -> dict:
    scored = [row["score"] for row in rows if row["score"]["retrieval_scored"]]
    if not scored:
        raise ValueError("Evaluation requires answerable cases")
    covered = sum(len(row["covered_groups"]) for row in scored)
    total = sum(row["group_count"] for row in scored)
    return {
        "answerable_questions": len(scored),
        "unanswerable_questions_not_scored": len(rows) - len(scored),
        "evidence_groups_covered": covered,
        "evidence_groups_total": total,
        "micro_evidence_coverage": covered / total,
        "fully_covered_questions": sum(row["all_groups_covered"] for row in scored),
        "mean_paper_coverage": sum(row["paper_coverage"] for row in scored) / len(scored),
    }
