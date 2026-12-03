"""Pinned CPU encoder with input-length checks and a model-specific vector cache."""

import hashlib
import json
import sqlite3
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class SentenceEncoder:
    def __init__(self, cache_dir: Path, vector_cache: Path, *, local_only: bool = True):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(4)
        self.model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device="cpu",
            cache_folder=str(cache_dir),
            local_files_only=local_only,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.max_tokens = self.model.max_seq_length
        self.dimension = self.model.get_embedding_dimension()
        self.signature = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "max_tokens": self.max_tokens,
            "dimension": self.dimension,
            "normalize_embeddings": True,
            "device": "cpu",
            "sentence_transformers": version("sentence-transformers"),
            "transformers": version("transformers"),
            "torch": version("torch"),
        }
        self.cache_namespace = json.dumps(self.signature, sort_keys=True)
        self.vector_cache = vector_cache
        self.vector_cache.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.last_cache_misses = 0
        with closing(sqlite3.connect(self.vector_cache)) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, data BLOB)"
            )
            connection.commit()

    def token_count(self, text: str) -> int:
        return len(
            self.model.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be nonempty")
        if any(self.token_count(text) > self.max_tokens for text in texts):
            raise ValueError(f"Text exceeds the embedding model's {self.max_tokens}-token limit")
        keys = [
            hashlib.sha256((self.cache_namespace + text).encode()).hexdigest() for text in texts
        ]
        with self.lock, closing(sqlite3.connect(self.vector_cache, timeout=30)) as connection:
            vectors = {}
            missing = {}
            for key, text in zip(keys, texts, strict=True):
                row = connection.execute(
                    "SELECT data FROM vectors WHERE key = ?", (key,)
                ).fetchone()
                if row is None:
                    missing[key] = text
                else:
                    vectors[key] = np.frombuffer(row[0], dtype=np.float32).copy()
            self.last_cache_misses = len(missing)
            if missing:
                encoded = self.model.encode(
                    list(missing.values()),
                    batch_size=32,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                for key, vector in zip(missing, encoded, strict=True):
                    vector = np.asarray(vector, dtype=np.float32)
                    if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
                        raise ValueError("Model returned an invalid embedding")
                    if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4):
                        raise ValueError("Model returned an unnormalized embedding")
                    vectors[key] = vector
                    connection.execute(
                        "INSERT OR REPLACE INTO vectors VALUES (?, ?)", (key, vector.tobytes())
                    )
                connection.commit()
            result = np.stack([vectors[key] for key in keys])
        if result.shape != (len(texts), self.dimension) or not np.isfinite(result).all():
            raise ValueError("Invalid embedding dimensions or non-finite values")
        if not np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-4):
            raise ValueError("Embeddings must have unit length")
        return result
