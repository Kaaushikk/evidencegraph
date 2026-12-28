"""Bounded, local OCR for pages that failed native extraction."""

import csv
import hashlib
import io
import re
import subprocess
import tempfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from backend.ingestion.ocr_tables import WordBox, aligned_numeric_rows


def tokens(text: str) -> Counter:
    return Counter(re.findall(r"[^\W_]+", text.casefold()))


class LocalOCR:
    def __init__(self, renderer: str, tesseract: str):
        self.renderer = renderer
        self.tesseract = tesseract
        self.signature = {
            "version": "tesseract-tsv-table-v2",
            "renderer": self._run([renderer, "-v"])[1].splitlines()[0],
            "engine": self._run([tesseract, "--version"])[0].splitlines()[0],
            "language": "eng",
            "max_render_pixels_per_side": 3000,
            "dpi": 300,
            "psm": 3,
            "min_mean_confidence": 85,
            "min_native_token_agreement": 0.80,
            "retry_render_pixels_per_side": 4000,
            "min_repeat_token_agreement": 0.95,
            "min_repeat_order_agreement": 0.85,
        }
        language_output = self._run([tesseract, "--list-langs"])[0]
        match = re.search(r'"([^\"]+)"', language_output)
        if not match:
            raise ValueError("Could not determine Tesseract language data directory")
        model = Path(match.group(1)) / "eng.traineddata"
        with model.open("rb") as stream:
            self.signature["language_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()

    @staticmethod
    def _run(args):
        result = subprocess.run(args, capture_output=True, timeout=120, check=True)
        return result.stdout.decode("utf-8", errors="replace"), result.stderr.decode(
            "utf-8", errors="replace"
        )

    def _recognize(self, path: Path, number: int, size: int):
        with tempfile.TemporaryDirectory(prefix="eg-ocr-") as directory:
            prefix = Path(directory) / "page"
            self._run(
                [
                    self.renderer,
                    "-f",
                    str(number),
                    "-l",
                    str(number),
                    "-r",
                    "300",
                    "-scale-to",
                    str(size),
                    "-singlefile",
                    "-gray",
                    "-png",
                    str(path),
                    str(prefix),
                ]
            )
            tsv, _ = self._run(
                [
                    self.tesseract,
                    str(prefix.with_suffix(".png")),
                    "stdout",
                    "-l",
                    "eng",
                    "--psm",
                    "3",
                    "tsv",
                ]
            )
        lines = []
        boxes = []
        previous = None
        scores = []
        for row in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
            if row["level"] != "5" or not row["text"].strip():
                continue
            key = tuple(row[name] for name in ("block_num", "par_num", "line_num"))
            if key != previous:
                lines.append([])
                boxes.append([])
                previous = key
            lines[-1].append(row["text"])
            scores.append(float(row["conf"]))
            boxes[-1].append(
                WordBox(
                    row["text"].strip(),
                    int(row["left"]),
                    int(row["top"]),
                    int(row["width"]),
                    int(row["height"]),
                    scores[-1],
                )
            )
        return "\n".join(" ".join(line) for line in lines), scores, aligned_numeric_rows(boxes)

    @staticmethod
    def _agreement(left: str, right: str) -> tuple[float, float]:
        reference, observed = tokens(left), tokens(right)
        overlap = sum((reference & observed).values())
        return overlap / max(1, sum(observed.values())), overlap / max(1, sum(reference.values()))

    def recover(self, path: Path, number: int, native_text: str) -> tuple[str, dict]:
        raw, scores, first_tables = self._recognize(path, number, 3000)
        reference = tokens(native_text)
        precision, recall = self._agreement(native_text, raw)
        mean = sum(scores) / max(1, len(scores))
        accepted = (
            len(scores) >= 30 and mean >= 85 and (not reference or min(precision, recall) >= 0.80)
        )
        repeat_agreement = None
        repeat_order = None
        method = "native_comparison" if reference else "confidence_only"
        retry_tables = []
        if not accepted:
            retry, retry_scores, retry_tables = self._recognize(path, number, 4000)
            repeat_agreement = min(self._agreement(raw, retry))
            repeat_order = SequenceMatcher(
                None, raw.casefold().split(), retry.casefold().split(), autojunk=False
            ).ratio()
            retry_mean = sum(retry_scores) / max(1, len(retry_scores))
            retry_precision, retry_recall = self._agreement(native_text, retry)
            if (
                len(retry_scores) >= 30
                and retry_mean >= 85
                and (not reference or min(retry_precision, retry_recall) >= 0.80)
            ):
                accepted = True
                raw, scores, mean = retry, retry_scores, retry_mean
                precision, recall = retry_precision, retry_recall
                method += "_retry"
            elif (
                len(scores) >= 30
                and mean >= 85
                and retry_mean >= 85
                and repeat_agreement >= 0.95
                and repeat_order >= 0.85
            ):
                # Native font mapping may be corrupt throughout the page. Require two
                # high-confidence raster passes to agree before indexing such a page.
                accepted = True
                method = "repeat_raster_agreement"
                if retry_mean > mean:
                    raw, scores, mean = retry, retry_scores, retry_mean
                    precision, recall = retry_precision, retry_recall
        elif first_tables:
            _, _, retry_tables = self._recognize(path, number, 4000)
        tables = [row.model_dump() for row in first_tables if row in retry_tables]
        return raw, {
            "accepted": accepted,
            "method": method,
            "word_count": len(scores),
            "mean_word_confidence": round(mean, 3),
            "native_token_precision": round(precision, 4) if reference else None,
            "native_token_recall": round(recall, 4) if reference else None,
            "repeat_token_agreement": round(repeat_agreement, 4)
            if repeat_agreement is not None
            else None,
            "repeat_order_agreement": round(repeat_order, 4) if repeat_order is not None else None,
            "table_rows": tables,
        }
