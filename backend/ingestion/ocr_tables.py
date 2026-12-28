"""Identify simple numeric tables from aligned OCR word boxes."""

import re
from dataclasses import dataclass

from backend.ingestion.models import OCRTableRow

NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?%?")


@dataclass(frozen=True)
class WordBox:
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float

    @property
    def center(self):
        return self.left + self.width / 2


def aligned_numeric_rows(lines: list[list[WordBox]]) -> list[OCRTableRow]:
    """Require one header line and at least two adjacent, position-aligned rows.

    Deliberately rejects multi-line headers, merged cells and nonnumeric matrices.
    The caller requires independent raster-scale agreement before retaining rows.
    """
    tables = []
    for index, line in enumerate(lines[:-2]):
        headers = [word for word in line if re.search(r"[A-Za-z]", word.text)]
        if not 2 <= len(headers) <= 6 or len({w.text for w in headers}) != len(headers):
            continue
        if any(a.left + a.width >= b.left for a, b in zip(headers, headers[1:])):
            continue
        rows = []
        previous_y = max(w.top for w in headers)
        for row in lines[index + 1 : index + 9]:
            numeric = [word for word in row if NUMBER.fullmatch(word.text)]
            if len(numeric) != len(headers):
                break
            label = [word for word in row if word.left < numeric[0].left]
            if not label or len(label) + len(numeric) != len(row):
                break
            height = max(w.height for w in row)
            y = min(w.top for w in row)
            if not 0 < y - previous_y <= height * 4:
                break
            if any(
                cell.confidence < 80 or abs(cell.center - head.center) > max(head.width / 2, height)
                for head, cell in zip(headers, numeric, strict=True)
            ):
                break
            if max(w.left + w.width for w in label) >= numeric[0].left:
                break
            rows.append(
                OCRTableRow(
                    header=" ".join(w.text for w in line),
                    row=" ".join(w.text for w in row),
                    label=" ".join(w.text for w in label),
                    cells={h.text: c.text for h, c in zip(headers, numeric, strict=True)},
                )
            )
            previous_y = y
        if len(rows) >= 2:
            tables.extend(rows)
    return tables
