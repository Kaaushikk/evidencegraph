"""Split overlong passages on word boundaries while retaining exact page offsets."""

import hashlib
import re

from backend.ingestion.models import Passage
from backend.retrieval.models import SearchWindow


def make_windows(passage: Passage, encoder, overlap_words: int = 20) -> list[SearchWindow]:
    if overlap_words < 0:
        raise ValueError("Overlap must be nonnegative")
    words = list(re.finditer(r"\S+", passage.text))
    windows = []
    start_word = 0
    while start_word < len(words):
        start = words[start_word].start()
        low, high = start_word + 1, len(words)
        best = start_word
        while low <= high:
            candidate = (low + high) // 2
            end = words[candidate - 1].end()
            if encoder.token_count(passage.text[start:end]) <= encoder.max_tokens:
                best = candidate
                low = candidate + 1
            else:
                high = candidate - 1
        if best == start_word:
            raise ValueError(f"A single word exceeds the token budget: {passage.passage_id}")
        end = words[best - 1].end()
        text = passage.text[start:end]
        token_count = encoder.token_count(text)
        assert token_count <= encoder.max_tokens
        identity = f"token-windows-v1:{passage.passage_id}:{start}:{end}:{text}"
        windows.append(
            SearchWindow(
                **{
                    **passage.model_dump(),
                    "text": text,
                    "char_start": passage.char_start + start,
                    "char_end": passage.char_start + end,
                    "word_count": best - start_word,
                },
                window_id=hashlib.sha256(identity.encode()).hexdigest(),
                token_count=token_count,
            )
        )
        if best == len(words):
            break
        start_word = max(start_word + 1, best - overlap_words)
    return windows
