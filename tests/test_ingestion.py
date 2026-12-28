import json

import httpx
import pytest
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.ingestion import download
from backend.ingestion.chunker import chunk_page
from backend.ingestion.models import ChunkSettings, PageText, Paper
from backend.ingestion.ocr import LocalOCR
from backend.ingestion.parser import assess_page_text, extract_pages, file_sha256, normalize_text
from backend.ingestion.pipeline import ingest, load_manifest


@pytest.fixture
def paper():
    return Paper(document_id="example", arxiv_id="2210.03629v3", title="Example", topic="test")


def write_pdf(path, texts):
    """Small real PDF with text and blank pages; no binary fixture or network needed."""
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=612, height=792)
        if text is None:
            continue
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
        )
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_page_provenance_and_chunk_coverage(tmp_path, paper):
    raw = tmp_path / "raw"
    raw.mkdir()
    words = [f"word{number}" for number in range(75)]
    write_pdf(raw / paper.filename, [" ".join(words), None, "Third page evidence."])
    output = tmp_path / "processed"
    report = ingest([paper], raw, output, ChunkSettings(max_words=20, overlap_words=5))
    snapshot = output / report["corpus_id"]
    pages = read_jsonl(snapshot / "pages.jsonl")
    passages = read_jsonl(snapshot / "passages.jsonl")
    assert [page["page_number"] for page in pages] == [1, 2, 3]
    assert report["blank_page_count"] == 1
    assert report["documents"][0]["blank_pages"] == [2]
    assert len({row["passage_id"] for row in passages}) == len(passages)
    for passage in passages:
        page = pages[passage["page_number"] - 1]
        assert page["text"][passage["char_start"] : passage["char_end"]] == passage["text"]
        assert passage["source_url"] == paper.source_url
        assert passage["pdf_url"].endswith(f"#page={passage['page_number']}")
        assert passage["pdf_sha256"] == file_sha256(raw / paper.filename)
        assert passage["word_count"] <= 20
    first_page_chunks = [row for row in passages if row["page_number"] == 1]
    assert set(" ".join(row["text"] for row in first_page_chunks).split()) == set(words)
    assert first_page_chunks[0]["text"].split()[-5:] == first_page_chunks[1]["text"].split()[:5]


def test_repeat_ingestion_is_identical_and_does_not_duplicate(tmp_path, paper):
    write_pdf(tmp_path / paper.filename, ["Evidence on the first page."])
    output = tmp_path / "output"
    first = ingest([paper], tmp_path, output, ChunkSettings())
    before = {path.name: path.read_bytes() for path in (output / first["corpus_id"]).iterdir()}
    second = ingest([paper], tmp_path, output, ChunkSettings())
    assert first == second
    assert before == {
        path.name: path.read_bytes() for path in (output / second["corpus_id"]).iterdir()
    }
    assert len([path for path in output.iterdir() if path.is_dir()]) == 1


def test_failed_ingestion_preserves_previous_snapshot(tmp_path, paper):
    write_pdf(tmp_path / paper.filename, ["Valid evidence."])
    output = tmp_path / "output"
    ingest([paper], tmp_path, output, ChunkSettings())
    previous = (output / "current.json").read_bytes()
    missing = paper.model_copy(update={"document_id": "missing"})
    with pytest.raises(ValueError, match="Missing PDF"):
        ingest([paper, missing], tmp_path, output, ChunkSettings())
    assert (output / "current.json").read_bytes() == previous
    assert not list(output.glob(".ingest-*"))


def test_damaged_snapshot_is_not_silently_reused(tmp_path, paper):
    write_pdf(tmp_path / paper.filename, ["Valid evidence."])
    output = tmp_path / "output"
    report = ingest([paper], tmp_path, output, ChunkSettings())
    (output / report["corpus_id"] / "passages.jsonl").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        ingest([paper], tmp_path, output, ChunkSettings())


def test_version_and_page_changes_affect_passage_identity(paper):
    page = PageText(document_id=paper.document_id, pdf_sha256="a" * 64, page_number=1, text="same")
    settings = ChunkSettings()
    first = chunk_page(page, paper, settings)[0].passage_id
    assert (
        chunk_page(page.model_copy(update={"page_number": 2}), paper, settings)[0].passage_id
        != first
    )
    assert (
        chunk_page(page, paper.model_copy(update={"arxiv_id": "2210.03629v2"}), settings)[
            0
        ].passage_id
        != first
    )
    assert chunk_page(page, paper, ChunkSettings(max_words=50))[0].passage_id != first


@pytest.mark.parametrize("content", [b"not a PDF", b"%PDF-broken"])
def test_corrupt_pdfs_fail_clearly(tmp_path, paper, content):
    path = tmp_path / paper.filename
    path.write_bytes(content)
    with pytest.raises(ValueError):
        extract_pages(path, paper)


def test_image_only_pdf_requires_ocr(tmp_path, paper):
    path = tmp_path / paper.filename
    write_pdf(path, [None])
    with pytest.raises(ValueError, match="OCR"):
        extract_pages(path, paper)


def test_ocr_only_recovers_failed_pages_and_keeps_native_passages(tmp_path, paper):
    write_pdf(tmp_path / paper.filename, ["Native evidence.", None, None])
    calls = []

    class FakeOCR:
        signature = {"version": "test"}

        def recover(self, path, number, native):
            calls.append(number)
            return "Recovered evidence.", {"accepted": number == 2}

    output = tmp_path / "output"
    original = ingest([paper], tmp_path, output, ChunkSettings())
    candidate = ingest([paper], tmp_path, output, ChunkSettings(), FakeOCR())
    assert calls == [2, 3]
    assert candidate["corpus_id"] != original["corpus_id"]
    assert candidate["ocr_recovered_page_count"] == 1
    assert candidate["quarantined_page_count"] == 1
    before = (output / original["corpus_id"] / "passages.jsonl").read_text()
    after = (output / candidate["corpus_id"] / "passages.jsonl").read_text().splitlines()
    assert json.loads(before) == json.loads(after[0])
    recovered = json.loads(after[1])
    assert recovered["ocr_recovered"] is True
    assert recovered["page_number"] == 2
    assert recovered["pdf_url"].endswith("#page=2")
    assert recovered["pdf_sha256"] == file_sha256(tmp_path / paper.filename)


def test_ocr_failure_keeps_page_quarantined(tmp_path, paper):
    write_pdf(tmp_path / paper.filename, ["Native evidence.", None])

    class FailedOCR:
        def recover(self, path, number, native):
            raise OSError("renderer unavailable")

    native, failed = extract_pages(tmp_path / paper.filename, paper, FailedOCR())
    assert native.ocr is None
    assert failed.quality_warnings == ["ocr_execution_failed"]
    assert failed.ocr == {"accepted": False, "method": "ocr_execution_failed"}
    assert not chunk_page(failed, paper, ChunkSettings())


def test_ocr_repeat_gate_requires_confidence_and_agreement(monkeypatch, tmp_path):
    ocr = object.__new__(LocalOCR)
    text = " ".join(f"word{number}" for number in range(40))
    scores = [93.0] * 40
    monkeypatch.setattr(ocr, "_recognize", lambda path, number, size: (text, scores, []))
    result, quality = ocr.recover(tmp_path / "paper.pdf", 1, "broken native")
    assert result == text
    assert quality["accepted"] and quality["method"] == "repeat_raster_agreement"

    def inconsistent(path, number, size):
        return (text if size == 3000 else "different words " * 40), scores, []

    monkeypatch.setattr(ocr, "_recognize", inconsistent)
    _, quality = ocr.recover(tmp_path / "paper.pdf", 1, "broken native")
    assert not quality["accepted"]


def test_checksum_mismatch_is_rejected(tmp_path, paper):
    path = tmp_path / paper.filename
    write_pdf(path, ["Evidence."])
    with pytest.raises(ValueError, match="checksum"):
        extract_pages(path, paper.model_copy(update={"sha256": "0" * 64}))


def test_pinning_expected_checksum_does_not_change_passage_ids(paper):
    page = PageText(
        document_id=paper.document_id, pdf_sha256="a" * 64, page_number=1, text="Evidence."
    )
    unpinned = chunk_page(page, paper, ChunkSettings())
    pinned = chunk_page(page, paper.model_copy(update={"sha256": "a" * 64}), ChunkSettings())
    assert unpinned == pinned


def test_manifest_rejects_duplicates_and_unsafe_ids(tmp_path, paper):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([paper.model_dump(), paper.model_dump()]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(path)
    with pytest.raises(ValidationError):
        Paper(document_id="../escape", arxiv_id="2210.03629v3", title="Unsafe", topic="test")


@pytest.mark.parametrize("max_words,overlap", [(10, 10), (10, 11), (10, -1), (0, 0)])
def test_invalid_chunk_settings(max_words, overlap):
    with pytest.raises(ValidationError):
        ChunkSettings(max_words=max_words, overlap_words=overlap)


def test_normalization_preserves_content_without_guessing_sections():
    assert (
        normalize_text("A re-\ntrieval\x00 method\nwith  spaces.")
        == "A retrieval method with spaces."
    )


def test_encoding_artifacts_are_flagged_and_not_chunked(paper):
    text = "Garbled diagram \x03 text"
    warnings = assess_page_text(text)
    assert warnings == ["unmapped_control_characters"]
    page = PageText(
        document_id=paper.document_id,
        pdf_sha256="a" * 64,
        page_number=2,
        text=text,
        quality_warnings=warnings,
    )
    assert chunk_page(page, paper, ChunkSettings()) == []
    assert assess_page_text("Valid math: α + β = γ") == []


def test_download_rejects_html_and_removes_partial_file(tmp_path, paper, monkeypatch):
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="HTML"))
    )
    monkeypatch.setattr(download.httpx, "Client", lambda **kwargs: client)
    with pytest.raises(ValueError, match="not a PDF"):
        download.download_papers([paper], tmp_path)
    assert not list(tmp_path.iterdir())


def test_download_is_cached_and_pinned(tmp_path, paper, monkeypatch):
    source = tmp_path / "source.pdf"
    write_pdf(source, ["Downloaded evidence."])
    paper = paper.model_copy(update={"sha256": file_sha256(source)})
    requests = []

    def handle(request):
        requests.append(request)
        assert str(request.url) == paper.pdf_url
        return httpx.Response(200, content=source.read_bytes())

    client_factory = httpx.Client
    monkeypatch.setattr(
        download.httpx,
        "Client",
        lambda **kwargs: client_factory(transport=httpx.MockTransport(handle)),
    )
    raw = tmp_path / "raw"
    download.download_papers([paper], raw)
    download.download_papers([paper], raw)
    assert len(requests) == 1
    assert (raw / paper.filename).read_bytes() == source.read_bytes()


def test_download_rejects_checksum_mismatch(tmp_path, paper, monkeypatch):
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"%PDF-fake"))
    )
    monkeypatch.setattr(download.httpx, "Client", lambda **kwargs: client)
    paper = paper.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="checksum"):
        download.download_papers([paper], tmp_path)
    assert not list(tmp_path.iterdir())
