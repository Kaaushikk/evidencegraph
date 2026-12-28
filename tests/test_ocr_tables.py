from types import SimpleNamespace

from backend.answers.models import CitedClaim, EvidenceQuote
from backend.answers.table_evidence import table_conflict, table_rows
from backend.ingestion.ocr_tables import WordBox, aligned_numeric_rows


def test_aligned_table_and_column_guard():
    def box(text, x, y, width=40):
        return WordBox(text, x, y, width, 20, 95)

    lines = [
        [box("Model-A", 200, 20), box("Model-B", 300, 20)],
        [box("Accuracy", 20, 50), box("19.2", 200, 50), box("28.3", 300, 50)],
        [box("Recall", 20, 80), box("40.1", 200, 80), box("51.2", 300, 80)],
    ]
    rows = aligned_numeric_rows(lines)
    assert len(rows) == 2
    assert rows[0].cells == {"Model-A": "19.2", "Model-B": "28.3"}
    source = SimpleNamespace(
        context_passage=None,
        text="Model-A Model-B Accuracy 19.2 28.3 Recall 40.1 51.2",
        ocr_table_rows=rows,
    )
    evidence = [EvidenceQuote(source_id="S1", quote="Accuracy 19.2 28.3")]
    who = {"S1": source}
    assert not table_conflict(CitedClaim(text="Model-B accuracy is 28.3.", evidence=evidence), who)
    assert table_conflict(CitedClaim(text="Model-B accuracy is 19.2.", evidence=evidence), who)
    assert table_conflict(
        CitedClaim(text="Model-A and Model-B accuracy are 28.3 and 19.2.", evidence=evidence), who
    )
    source.text = "Accuracy 19.2 28.3"
    assert not table_rows(source)
    # No stable column alignment means no structured evidence.
    lines[2][-1] = box("51.2", 400, 80)
    assert not aligned_numeric_rows(lines)
