"""Data contracts for the initial arXiv corpus and extracted passages."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Paper(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,79}$")
    arxiv_id: str = Field(pattern=r"^\d{4}\.\d{4,5}v[1-9]\d*$")
    title: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @property
    def source_url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv_id}"

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{self.arxiv_id}"

    @property
    def filename(self) -> str:
        return f"{self.document_id}-{self.arxiv_id}.pdf"


class ChunkSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_words: int = Field(default=180, ge=10, le=1000)
    overlap_words: int = Field(default=30, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap_words >= self.max_words:
            raise ValueError("overlap_words must be smaller than max_words")
        return self


class PageText(BaseModel):
    document_id: str
    pdf_sha256: str
    page_number: int = Field(ge=1)
    text: str
    quality_warnings: list[str] = Field(default_factory=list)
    ocr: dict | None = None


class OCRTableRow(BaseModel):
    header: str
    row: str
    label: str
    cells: dict[str, str]


class Passage(BaseModel):
    passage_id: str
    document_id: str
    arxiv_id: str
    title: str
    source_url: str
    pdf_url: str
    pdf_sha256: str
    page_number: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    word_count: int = Field(gt=0)
    text: str
    ocr_recovered: bool | None = None
    ocr_table_rows: list[OCRTableRow] | None = None
