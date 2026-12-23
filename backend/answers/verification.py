"""Conservative citation-attribution rules; not a semantic entailment verifier."""

import re
import unicodedata

from backend.answers.models import (
    ClaimAssessment,
    ClaimVerificationReport,
    DraftAnswer,
    GenerationFailed,
    TokenUsage,
)

POLICY_VERSION = "citation-attribution-v1"


def mentioned_methods(text: str, catalog: set[str]) -> set[str]:
    """Match known document IDs, preferring Self-RAG over its nested RAG substring."""
    text = unicodedata.normalize("NFKC", text)
    occupied, found = [], set()
    for method in sorted(catalog, key=lambda item: (-len(item), item)):
        pattern = r"(?<!\w)" + r"[-\s]+".join(map(re.escape, method.split("-"))) + r"(?!\w)"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if any(match.start() < end and match.end() > start for start, end in occupied):
                continue
            occupied.append(match.span())
            found.add(method)
    return found


def verify_and_filter(
    draft: DraftAnswer, sources, *, method_catalog: set[str], contextual: bool = False
):
    if not draft.claims:
        raise GenerationFailed("Attribution checks require at least one claim")
    known = {source.source_id: source for source in sources}
    catalog = method_catalog | {source.document_id for source in sources}
    assessments, retained, removed = [], [], []
    for index, claim in enumerate(draft.claims, 1):
        named = mentioned_methods(claim.text, catalog)
        anchored = set()
        for evidence in claim.evidence:
            if evidence.source_id not in known:
                raise GenerationFailed("Attribution source is outside the supplied context")
            source = known[evidence.source_id]
            quoted = mentioned_methods(evidence.quote, catalog)
            anchored.update(quoted)
            # Own-paper provenance supports its named method unless the quote points
            # at a competing named method without naming the paper's method itself.
            own_result = contextual and re.search(
                r"\b(?:our|the proposed)\s+"
                r"(?:method|model|approach|system|framework|technique|results?)\b",
                evidence.quote,
                re.IGNORECASE,
            )
            generic_rag = contextual and quoted == {"rag"} and source.document_id != "rag"
            if not quoted or source.document_id in quoted or own_result or generic_rag:
                anchored.add(source.document_id)
        missing = named - anchored
        if missing:
            verdict = "needs_review"
            detail = "Named method lacks own-paper or explicit-quote attribution: " + ", ".join(
                sorted(missing)
            )
            removed.append(index)
        elif named:
            verdict = "attribution_anchored"
            detail = "Attribution is anchored; factual entailment and scope are not assessed."
            retained.append(index)
        else:
            verdict = "not_assessed"
            detail = "No recognized method name; factual support is not assessed by this guard."
            retained.append(index)
        assessments.append(
            ClaimAssessment(
                claim_index=index,
                verdict=verdict,
                named_methods=sorted(named),
                unanchored_methods=sorted(missing),
                explanation=detail,
            )
        )
    selected = [draft.claims[index - 1].model_copy(deep=True) for index in retained]
    limitations = list(draft.limitations)
    if removed:
        limitations = [
            *limitations[:4],
            "Claims with ambiguous method attribution were withheld; clearer evidence is needed.",
        ]
    filtered = DraftAnswer(
        status="answered" if selected else "insufficient_evidence",
        claims=selected,
        limitations=limitations,
    )
    report = ClaimVerificationReport(
        assessments=assessments,
        policy_version=POLICY_VERSION + ("+contextual-v1" if contextual else ""),
        recognized_methods=sorted(catalog),
        retained_claim_indices=retained,
        removed_claim_indices=removed,
        original_claims=[claim.model_copy(deep=True) for claim in draft.claims],
    )
    return filtered, report, TokenUsage(input_tokens=0, output_tokens=0)
