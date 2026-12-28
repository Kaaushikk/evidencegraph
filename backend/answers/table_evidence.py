"""Expose coordinate-verified OCR table rows and reject swapped numeric cells."""

import re

from backend.retrieval.context import evidence_context

TABLE_INSTRUCTION = (
    " For coordinate-verified OCR table rows, use the named column-to-value mapping. "
    "For numeric cells, write a separate claim for each column and row, and cite the "
    "excerpt containing the rows. Do not assign a number to a different column."
)


def table_rows(source):
    context = evidence_context(source)
    return [
        row.model_dump()
        for row in (context.ocr_table_rows or [])
        if row.header in context.text and row.row in context.text
    ]


def table_conflict(claim, sources_by_id) -> bool:
    for ref in claim.evidence:
        source = sources_by_id[ref.source_id]
        for row in table_rows(source):
            if not re.search(
                r"(?<!\w)" + re.escape(row["label"].split()[0]) + r"(?!\w)",
                claim.text,
                re.IGNORECASE,
            ):
                continue
            # Remove model-name digits before examining reported measurements.
            remainder = claim.text
            named = []
            for column, value in row["cells"].items():
                pattern = r"(?<!\w)" + re.escape(column) + r"(?!\w)"
                if re.search(pattern, claim.text, re.IGNORECASE):
                    named.append(value)
                    remainder = re.sub(pattern, "", remainder, flags=re.IGNORECASE)
            numbers = re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?(?!\w)", remainder)
            cell_values = {v.rstrip("%") for v in row["cells"].values()}
            mentioned = {v.rstrip("%") for v in numbers} & cell_values
            if named and mentioned and (len(named) != 1 or mentioned != {named[0].rstrip("%")}):
                return True
    return False
