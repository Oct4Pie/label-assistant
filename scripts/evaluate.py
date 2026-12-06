"""Compare retrieval variants and score answers against version-pinned source rubrics."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from labelqa.answer import Answer
from labelqa.config import Settings
from labelqa.service import Outcome
from labelqa.store import Hit, Store
from labelqa.web import make_assistant


class Reference(BaseModel):
    label_id: str
    section: str
    phrase: str


class Case(BaseModel):
    id: str
    drug: str
    split: str
    kind: str
    question: str
    references: list[Reference] = Field(default_factory=list)


GOLDEN = Path("eval/golden.jsonl")


def load_cases(split: str) -> list[Case]:
    cases = [Case.model_validate_json(line) for line in GOLDEN.read_text().splitlines()]
    if split == "smoke":
        return [
            case
            for case in cases
            if case.split == "held_out"
            and (not case.references or int(case.id.rsplit("-", 1)[-1]) <= 3)
        ]
    if split in {"held_out", "train"}:
        return [case for case in cases if case.split == split]
    return cases


def recall(hits: list[Hit], refs: list[Reference], k: int) -> float:
    pairs = {(hit.label_id, hit.section) for hit in hits[:k]}
    expected = {(ref.label_id, ref.section) for ref in refs}
    return len(pairs & expected) / len(expected)


def evidence_hit(hits: list[Hit], refs: list[Reference], k: int) -> bool:
    return any(
        hit.label_id == ref.label_id
        and hit.section == ref.section
        and ref.phrase.casefold() in hit.body.casefold()
        for hit in hits[:k]
        for ref in refs
    )


def grade(store: Store, case: Case, answer: Answer) -> tuple[bool, int]:
    invalid = 0
    for citation in answer.citations:
        row = store.section(citation.label_id, citation.section)
        invalid += (
            row is None or citation.quote not in row["body"] or case.drug not in row["aliases"]
        )
    if not case.references:
        return answer.refused and not answer.citations, invalid
    correct = (
        not answer.refused
        and bool(answer.citations)
        and answer.answer == "\n\n".join(citation.quote for citation in answer.citations)
        and all(
            any(
                citation.label_id == reference.label_id
                and citation.section == reference.section
                and reference.phrase.casefold() in citation.quote.casefold()
                for citation in answer.citations
            )
            for reference in case.references
        )
    )
    return correct and invalid == 0, invalid


def score(store: Store, case: Case, outcome: Outcome, elapsed: float) -> dict[str, Any]:
    correct, invalid = grade(store, case, outcome.answer)
    retrieval = {}
    if case.references:
        for name, stage in outcome.trace.stages.items():
            retrieval[name] = {
                "recall_at_1": recall(stage, case.references, 1),
                "recall_at_5": recall(stage, case.references, 5),
                "evidence_at_5": evidence_hit(stage, case.references, 5),
            }
    return {
        "id": case.id,
        "kind": case.kind,
        "drug": case.drug,
        "correct": correct,
        "refused": outcome.answer.refused,
        "citations": len(outcome.answer.citations),
        "invalid": invalid,
        "retrieval": retrieval,
        "stage_ms": outcome.trace.milliseconds,
        "elapsed_ms": elapsed,
        "provider_ms": outcome.provider_ms,
        "cost_usd": outcome.cost_usd,
        "input_tokens": outcome.usage.input_tokens,
        "output_tokens": outcome.usage.output_tokens,
        "reason": outcome.reason,
        "answer": outcome.answer.model_dump(),
    }


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def summarize(rows: list[dict]) -> dict:
    positives = [row for row in rows if row["kind"] == "answerable"]
    negatives = [row for row in rows if row["kind"] != "answerable"]
    retrieval: dict[str, list[dict]] = defaultdict(list)
    timings: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, metric in row["retrieval"].items():
            retrieval[key].append(metric)
        for key, elapsed in row["stage_ms"].items():
            timings[key].append(elapsed)
    # A policy refusal on an answerable case counts as zero retrieval recall.
    retrieval_summary = {
        name: {
            metric: sum(row[metric] for row in metrics) / len(positives)
            for metric in ("recall_at_1", "recall_at_5", "evidence_at_5")
        }
        for name, metrics in retrieval.items()
    }
    return {
        "n": len(rows),
        "answerable": len(positives),
        "unanswerable": len(negatives),
        "correct_answers": sum(row["correct"] for row in positives),
        "refused_unanswerable": sum(row["correct"] for row in negatives),
        "false_refusals": sum(row["refused"] for row in positives),
        "citations": sum(row["citations"] for row in rows),
        "invalid_citations": sum(row["invalid"] for row in rows),
        "latency_ms_p50": statistics.median(row["elapsed_ms"] for row in rows),
        "latency_ms_p95": percentile([row["elapsed_ms"] for row in rows], 0.95),
        "provider_ms_p50_reached": (
            statistics.median(provider_times)
            if (provider_times := [row["provider_ms"] for row in rows if row["provider_ms"]])
            else 0
        ),
        "model_cost_usd_per_question": statistics.mean(row["cost_usd"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "retrieval": retrieval_summary,
        "stages_ms_p50": {name: statistics.median(values) for name, values in timings.items()},
    }


def table(runs: dict[str, dict]) -> str:
    lines = [
        "| Run | Recall@1 | Recall@5 | Evidence@5 | Correct | Refused negatives | False refusals | Invalid citations | p50 / p95 ms | Model $/question |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, run in runs.items():
        stage = name.split("/")[1]
        retrieval = run["retrieval"].get(stage, {})
        lines.append(
            f"| {name} | {retrieval.get('recall_at_1', 0):.1%} | "
            f"{retrieval.get('recall_at_5', 0):.1%} | {retrieval.get('evidence_at_5', 0):.1%} | "
            f"{run['correct_answers']}/{run['answerable']} | "
            f"{run['refused_unanswerable']}/{run['unanswerable']} | "
            f"{run['false_refusals']}/{run['answerable']} | "
            f"{run['invalid_citations']}/{run['citations']} | "
            f"{run['latency_ms_p50']:.2f} / {run['latency_ms_p95']:.2f} | "
            f"{run['model_cost_usd_per_question']:.8f} |"
        )
    return "\n".join(lines) + "\n"


def gate(report: dict[str, dict]) -> list[str]:
    primary = "postgres/rerank/fake"
    errors = [] if primary in report else [f"{primary}: missing primary quality run"]
    for name, row in report.items():
        if row["invalid_citations"]:
            errors.append(f"{name}: {row['invalid_citations']} invalid citations")
        if row["refused_unanswerable"] != row["unanswerable"]:
            errors.append(f"{name}: unanswerable question answered")
        if name == primary:
            if not row["answerable"] or not row["unanswerable"]:
                errors.append(f"{name}: gate requires positive and negative cases")
            floor = 0.75
            if row["correct_answers"] < row["answerable"] * floor:
                errors.append(f"{name}: correctness below {floor:.0%}")
            if row["retrieval"].get("rerank", {}).get("recall_at_5", 0) < 0.95:
                errors.append(f"{name}: recall@5 below 95%")
            if row["false_refusals"] > row["answerable"] * 0.10:
                errors.append(f"{name}: false refusals exceed 10%")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["all", "smoke", "held_out", "train"], default="all")
    parser.add_argument(
        "--strategy", choices=["vector", "hybrid", "rerank", "compare"], default="compare"
    )
    parser.add_argument("--keyword", choices=["postgres", "opensearch", "both"], default="postgres")
    parser.add_argument("--provider", choices=["fake", "ollama", "hosted"], default="fake")
    parser.add_argument("--onnx-dir", type=Path)
    parser.add_argument("--limit", type=int, help="Run a bounded prefix for local iteration")
    parser.add_argument("--output", type=Path, default=Path(".local/eval.json"))
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    if args.gate and (
        args.provider != "fake"
        or args.onnx_dir is not None
        or args.keyword == "opensearch"
        or args.strategy not in {"rerank", "compare"}
    ):
        parser.error("--gate requires the Postgres lexical reranker and fake provider")
    cases = load_cases(args.split)
    if not cases:
        parser.error("no golden cases selected")
    if args.limit is not None:
        if args.limit < 1 or args.gate:
            parser.error("limit must be positive and cannot be combined with gate")
        positive = [case for case in cases if case.references][: (args.limit + 1) // 2]
        negative = [case for case in cases if not case.references][: args.limit // 2]
        cases = positive + negative
    settings = Settings(provider=args.provider)
    store = Store(settings.database_conninfo())
    store.open()
    runs: dict[str, dict] = {}
    details = {}
    keywords = ["postgres", "opensearch"] if args.keyword == "both" else [args.keyword]
    strategies = ["vector", "hybrid", "rerank"] if args.strategy == "compare" else [args.strategy]
    try:
        for keyword in keywords:
            for strategy in strategies:
                if strategy == "vector" and keyword == "opensearch" and args.keyword == "both":
                    continue
                if args.onnx_dir and strategy != "rerank":
                    continue
                name = f"{keyword}/{strategy}/{args.provider}" + ("/onnx" if args.onnx_dir else "")
                assistant = make_assistant(
                    settings.model_copy(
                        update={
                            "strategy": strategy,
                            "keyword": keyword,
                            "onnx_dir": args.onnx_dir,
                        }
                    ),
                    store,
                )
                rows = []
                for case in cases:
                    start = time.perf_counter()
                    outcome = assistant.ask(case.question)
                    elapsed = (time.perf_counter() - start) * 1000
                    rows.append(score(store, case, outcome, elapsed))
                runs[name] = summarize(rows)
                details[name] = rows
    finally:
        store.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "platform": platform.platform(),
        "split": args.split,
        "model": settings.model,
        "golden_sha256": hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
        "summary": runs,
        "cases": details,
    }
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    markdown = table(runs)
    args.output.with_suffix(".md").write_text(markdown)
    print(markdown)
    if args.gate and (failures := gate(runs)):
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
