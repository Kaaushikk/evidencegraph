"""Run table-aware adaptive answers and blindly regrade matched saved controls."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from fastapi.testclient import TestClient

from backend.answers.models import DraftAnswer, GenerationFailed, SourceRecord
from backend.answers.provider import create_generator
from backend.answers.service import validate_draft
from backend.config import Settings
from backend.ingestion.pipeline import json_text
from backend.main import create_app
from backend.retrieval.index import load_snapshot
from evaluations.development_support import DevelopmentSet, validate_labels
from evaluations.grade_finalized_answers import PROMPT, PairGrade, TripleGrade
from evaluations.run_finalized_answers import ARMS, FOCUS_ARMS, run_case

VARIANTS = ("native", "candidate", "table")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json_text(data), encoding="utf-8")
    temp.replace(path)


def load_checkpoint(path, identity):
    if path.exists():
        value = read(path)
        if value["identity"] != identity:
            raise ValueError("Checkpoint belongs to a different experiment")
        return value
    return {"identity": identity, "cases": {}}


def identity_for(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, split, settings, focused=False, anchored=False, supplemental=False):
    name = "benchmark-held-out-v9" if split == "held-out" else "development-expanded-v2"
    dataset_path = root / f"{name}-table.json"
    dataset = DevelopmentSet.model_validate_json(dataset_path.read_bytes())
    corpus_id, passages = load_snapshot(settings.corpus_dir)
    validate_labels(dataset, corpus_id, passages)
    index = read(settings.retrieval_dir / "current.json")
    original = {variant: root / f"{variant}-{split}-audit.json" for variant in VARIANTS[:2]}
    control_arm, arm, mode = "adaptive", "adaptive", "adaptive"
    configuration = ARMS["adaptive"]
    if focused:
        control_split = "comparison" if split == "held-out" else "development"
        original = {"native": root.parent / f"attribution-final-{control_split}-audit.json"}
        mode = "focused"
        control_arm = arm = "paper_focused"
        configuration = FOCUS_ARMS["paper_focused"]
    if anchored:
        original["table"] = root / f"table-{split}-focused-audit.json"
        mode = "anchored"
    if supplemental:
        original.pop("table")
        original["anchored"] = root / f"table-{split}-anchored-audit.json"
        mode = "supplemental"
    controls = {variant: read(path) for variant, path in original.items()}
    control_config = controls["native"]["metadata"]
    actual_config = {
        "model": settings.ollama_model,
        "thinking": settings.ollama_thinking,
        "context_tokens": settings.ollama_context_tokens,
        "answer_tokens": settings.answer_max_output_tokens,
        "context_chars": settings.answer_context_max_chars,
    }
    if any(control_config[k] != v for k, v in actual_config.items()):
        raise ValueError("Control configuration changed")
    identity = {
        "dataset_hash": identity_for(dataset_path),
        "corpus_id": corpus_id,
        "index_id": index["index_id"],
        "settings": actual_config,
        "control_hashes": {k: identity_for(p) for k, p in original.items()},
        "adaptive_arm": configuration,
        "control_arm": control_arm,
        "policy": "spatial-table-focused-v1" if focused else "spatial-table-native-preference-v1",
    }
    # Preserve the identity of the completed first experiment.
    if not focused:
        identity.pop("control_arm")
    if anchored:
        identity["policy"] = "native-anchored-ocr-v1"
        identity["reference_index_id"] = read(
            settings.ocr_reference_retrieval_dir / "current.json"
        )["index_id"]
    if supplemental:
        identity["policy"] = "native-ocr-sidecar-v1"
    audit_path = root / f"table-{split}-{mode}-audit.json"
    audit = load_checkpoint(audit_path, identity)
    with TestClient(create_app(settings)) as client:
        for case in dataset.cases:
            if case.id in audit["cases"]:
                continue
            attempt = run_case(client, case, arm, {arm: configuration})
            audit["cases"][case.id] = attempt
            save(audit_path, audit)
            print(
                f"{split} {case.id} {attempt.get('http_status')} {attempt['seconds']}s", flush=True
            )
    return dataset, controls, audit, audit_path


def grade(
    root,
    split,
    dataset,
    controls,
    audit,
    audit_path,
    settings,
    focused=False,
    anchored=False,
    supplemental=False,
):
    mode = "focused" if focused else "adaptive"
    variants = ("native", "table") if focused else VARIANTS
    new_variant = "table"
    if anchored:
        mode = "anchored"
        variants = ("native", "table", "anchored")
        new_variant = "anchored"
    if supplemental:
        mode = "supplemental"
        variants = ("native", "anchored", "supplemental")
        new_variant = "supplemental"
    path = root / f"table-{split}-{mode}-grades.json"
    result = load_checkpoint(
        path,
        {
            "audit_hash": identity_for(audit_path),
            "controls": audit["identity"]["control_hashes"],
            "model": settings.ollama_model,
        },
    )
    generator = create_generator(settings)
    try:
        for index, case in enumerate(dataset.cases):
            if case.id in result["cases"]:
                continue
            attempts = {
                v: (
                    d["cases"][case.id]
                    if anchored and v in {"table", "anchored"}
                    else d["cases"][case.id][audit["identity"].get("control_arm", "adaptive")]
                )
                for v, d in controls.items()
            }
            attempts[new_variant] = audit["cases"][case.id]
            for attempt in attempts.values():
                if attempt["http_status"] == 200:
                    validate_draft(
                        DraftAnswer.model_validate(attempt["answer"]),
                        [SourceRecord.model_validate(s) for s in attempt["sources"]],
                    )
            row = {
                "expected": case.expected_status,
                "reference_point_count": len(case.reference_points),
            }
            offset = index % len(variants)
            order = variants[offset:] + variants[:offset]
            slots = dict(zip("ABC"[: len(variants)], order, strict=True))
            answers = {s: attempts[v].get("answer", {}) for s, v in slots.items()}
            points = dict(enumerate(case.reference_points, 1))
            judgments = {}
            if case.expected_status == "answered" and any(
                a.get("status") == "answered" for a in answers.values()
            ):
                payload = {
                    "question": case.question,
                    "reference_points": points,
                    "answers": answers,
                }
                grades, _, _ = generator.generate_structured(
                    PROMPT, json_text(payload), PairGrade if len(variants) == 2 else TripleGrade
                )
                judgments = grades.model_dump()
            for slot, variant in slots.items():
                attempt = attempts[variant]
                answer = answers[slot]
                labels = judgments.get(slot, {"supported_points": [], "unsupported_claim": False})
                if answer.get("status") != "answered" or case.expected_status != "answered":
                    labels = {"supported_points": [], "unsupported_claim": False}
                ids = labels["supported_points"]
                if len(ids) != len(set(ids)) or not set(ids) <= points.keys():
                    raise GenerationFailed(f"Invalid grade IDs for {case.id}")
                row[variant] = {
                    **labels,
                    "status": answer.get("status"),
                    "http_status": attempt["http_status"],
                    "seconds": attempt["seconds"],
                    "citations": sum(len(c["evidence"]) for c in answer.get("claims", [])),
                }
            result["cases"][case.id] = row
            save(path, result)
            print(f"Graded {split} {case.id}", flush=True)
    finally:
        generator.close()
    return result


def summarize(rows, variants=VARIANTS):
    result = {}
    for variant in variants:
        answerable = [r for r in rows if r["expected"] == "answered"]
        result[variant] = {
            "complete": sum(
                r[variant]["status"] == "answered"
                and len(r[variant]["supported_points"]) == r["reference_point_count"]
                and not r[variant]["unsupported_claim"]
                for r in answerable
            ),
            "supported_points": sum(len(r[variant]["supported_points"]) for r in answerable),
            "unsupported_answers": sum(r[variant]["unsupported_claim"] for r in answerable),
            "correct_abstentions": sum(
                r["expected"] == r[variant]["status"] == "insufficient_evidence" for r in rows
            ),
            "errors": sum(r[variant]["http_status"] != 200 for r in rows),
            "citations": sum(r[variant]["citations"] for r in rows),
            "median_seconds": median(r[variant]["seconds"] for r in rows),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--focused", action="store_true")
    parser.add_argument(
        "--anchored", action="store_true", help="Use native-anchored focused retrieval"
    )
    parser.add_argument(
        "--supplemental", action="store_true", help="Use separate OCR answer context"
    )
    args = parser.parse_args()
    if args.supplemental:
        args.anchored = True
    if args.anchored:
        args.focused = True
    settings = Settings(
        generation_provider="ollama",
        generation_timeout_seconds=120,
        corpus_dir=args.root / "table-corpus",
        retrieval_dir=args.root / "table-index",
        ocr_context_weight=1.0 if args.focused else 0.9,
        ocr_reference_corpus_dir=args.root / "native-corpus" if args.anchored else None,
        ocr_reference_retrieval_dir=args.root / "native-index" if args.anchored else None,
        ocr_supplemental_context=args.supplemental,
    )
    all_cases = {}
    for split in ("development", "held-out"):
        data = run(args.root, split, settings, args.focused, args.anchored, args.supplemental)
        graded = grade(
            args.root, split, *data, settings, args.focused, args.anchored, args.supplemental
        )
        all_cases.update(graded["cases"])
    report = {
        "question_count": len(all_cases),
        "summary": summarize(
            list(all_cases.values()),
            ("native", "anchored", "supplemental")
            if args.supplemental
            else ("native", "table", "anchored")
            if args.anchored
            else ("native", "table")
            if args.focused
            else VARIANTS,
        ),
        "cases": all_cases,
        "same_model_blind_grading": True,
    }
    save(
        args.root
        / (
            "table-supplemental-comparison.json"
            if args.supplemental
            else "table-anchored-comparison.json"
            if args.anchored
            else "table-focused-comparison.json"
            if args.focused
            else "table-adaptive-comparison.json"
        ),
        report,
    )
    print(json_text(report["summary"]))


if __name__ == "__main__":
    main()
