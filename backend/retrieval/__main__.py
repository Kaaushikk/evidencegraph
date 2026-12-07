import argparse
import json

from qdrant_client import QdrantClient

from backend.config import Settings
from backend.retrieval.encoder import SentenceEncoder
from backend.retrieval.index import build_index
from backend.retrieval.models import SearchRequest
from backend.retrieval.service import SearchEngine


def main():
    parser = argparse.ArgumentParser(description="Build or query EvidenceGraph's hybrid index")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Download the pinned model if needed and build the index")
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--document-id")
    search.add_argument("--mode", choices=["dense", "keyword", "hybrid"], default="dense")
    search.add_argument("--expand-parent", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    if args.command == "index":
        encoder = SentenceEncoder(
            settings.model_cache_dir,
            settings.retrieval_dir / "vectors.sqlite3",
            local_only=False,
        )
        client = QdrantClient(url=settings.qdrant_url, timeout=30)
        try:
            result = build_index(client, encoder, settings.corpus_dir, settings.retrieval_dir)
            result = {**result, "embedding_cache_misses": encoder.last_cache_misses}
        finally:
            client.close()
        print(json.dumps(result, indent=2))
    else:
        engine = SearchEngine(settings)
        try:
            result = engine.search(
                SearchRequest(
                    query=args.query,
                    top_k=args.top_k,
                    document_id=args.document_id,
                    mode=args.mode,
                    expand_parent=args.expand_parent,
                )
            )
            print(result.model_dump_json(indent=2))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
