from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.config import get_settings
from src.evaluation.judge import deterministic_judge
from src.evaluation.metrics import hit_at_5, mean, mrr_at_5
from src.graph.workflow import build_workflow, run_query
from src.retrieval.indexer import QdrantIndex
from src.retrieval.search import Retriever


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def run_evaluation(methods: list[str], thresholds_path: str, settings=None) -> tuple[dict, dict]:
    settings = settings or get_settings()
    index = QdrantIndex(settings)
    corpus_path = Path("data/geopolitics_docs")
    if not corpus_path.exists() or not any(corpus_path.glob("*.md")):
        raise RuntimeError("Geopolitics corpus is missing. Run scripts/fetch_geopolitics_docs.py first.")
    index.build(corpus_path)
    retriever = Retriever(index.client, index.embedder)
    questions = load_jsonl("eval/ground_truth.jsonl")
    thresholds = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    all_results: dict[str, list[dict]] = {}

    for method in methods:
        workflow = build_workflow(retriever, settings)
        rows: list[dict] = []
        hits: list[float] = []
        mrrs: list[float] = []
        answers: list[float] = []
        hallucinations: list[float] = []
        latencies: list[float] = []
        started = time.perf_counter()
        for question in questions:
            state = run_query(workflow, question["question"], method, settings.trace_dir)
            chunks = state.get("chunks", [])
            answer = state.get("answer", "")
            hit = hit_at_5(chunks, question)
            mrr = mrr_at_5(chunks, question)
            context = " ".join(chunk["text"] for chunk in chunks)
            judged = deterministic_judge(
                answer,
                question["ground_truth_answer"],
                question["is_answerable"],
                context,
            )
            answer_score = 1.0 if judged.correct else 0.0
            hallucinated = 1.0 - judged.faithfulness
            if hit is not None and mrr is not None:
                hits.append(hit)
                mrrs.append(mrr)
            answers.append(answer_score)
            hallucinations.append(float(hallucinated > 0))
            latencies.append(state.get("retrieval_latency_ms", 0.0))
            rows.append({
                "question_id": question["question_id"],
                "category": question["category"],
                "retrieval_hit": None if hit is None else bool(hit),
                "mrr": mrr,
                "answer_correct": judged.correct,
                "hallucinated": hallucinated > 0,
                "hallucination_score": hallucinated,
                "latency_ms": state.get("retrieval_latency_ms", 0.0),
                "generated_answer": answer,
                "retrieved_chunks": [
                    {"doc_path": c["doc_path"], "section": c["section"], "rank": c["rank"]}
                    for c in chunks
                ],
                "ground_truth_answer": question["ground_truth_answer"],
            })
        all_results[method] = rows
        rows_summary = {
            "method": method,
            "retrieval_hit_at_5": mean(hits),
            "mrr_at_5": mean(mrrs),
            "answer_accuracy": mean(answers),
            "hallucination_rate": mean(hallucinations),
            "avg_latency_ms": mean(latencies),
            "elapsed_ms": (time.perf_counter() - started) * 1000,
        }
        all_results.setdefault("_summary", []).append(rows_summary)

    results = all_results.pop("_summary")
    report = {
        "thresholds": thresholds,
        "generation_mode": "llm" if settings.rag_use_llm else "extractive",
        "generation_model": settings.llm_model if settings.rag_use_llm else None,
        "methods": results,
        "per_question": all_results,
    }
    return report, report


def write_reports(report: dict, run_name: str | None = None) -> Path:
    reports = Path("reports")
    attempts = reports / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        run_number = 1
        while list(attempts.glob(f"attempt_{run_number:03d}_*")):
            run_number += 1
        run_name = f"attempt_{run_number:03d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    destination = attempts / run_name
    destination.mkdir(parents=True, exist_ok=False)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    (destination / "eval_results.json").write_text(serialized, encoding="utf-8")
    (reports / "eval_results.json").write_text(serialized, encoding="utf-8")
    lines = [
        "# RAG Evaluation Summary",
        "",
        "| Method | Retrieval Hit@5 | MRR@5 | Answer Accuracy | Hallucination Rate | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["methods"]:
        lines.append(
            f"| {row['method']} | {row['retrieval_hit_at_5']:.3f} | {row['mrr_at_5']:.3f} | "
            f"{row['answer_accuracy']:.3f} | {row['hallucination_rate']:.3f} | {row['avg_latency_ms']:.1f} |"
        )
    summary = "\n".join(lines) + "\n"
    (destination / "eval_summary.md").write_text(summary, encoding="utf-8")
    (reports / "eval_summary.md").write_text(summary, encoding="utf-8")

    failures = []
    for method, rows in report["per_question"].items():
        for row in rows:
            if row["retrieval_hit"] is False or not row["answer_correct"]:
                failures.append({
                    "method": method,
                    "question_id": row["question_id"],
                    "wrong_chunk_retrieved": row["retrieval_hit"] is False,
                    "right_chunk_retrieved_but_generation_failed": (
                        row["retrieval_hit"] is True and not row["answer_correct"]
                    ),
                    "generated_answer": row["generated_answer"],
                })
    failure_json = json.dumps(failures, indent=2, ensure_ascii=False)
    (destination / "failures.json").write_text(failure_json, encoding="utf-8")
    (reports / "failures.json").write_text(failure_json, encoding="utf-8")
    return destination


def enforce_gate(report: dict) -> bool:
    thresholds = report["thresholds"]
    summaries = {row["method"]: row for row in report["methods"]}
    best = thresholds["best_method"]
    best_row = summaries.get(best)
    if not best_row:
        return False
    if thresholds.get("require_all_methods_pass"):
        required_methods = {"simple", "semantic", "hybrid", "rerank"}
        if not required_methods.issubset(summaries):
            return False
        rows_to_check = [summaries[method] for method in required_methods]
    else:
        rows_to_check = [best_row]
    passed = all(
        row["retrieval_hit_at_5"] >= thresholds["min_retrieval_hit_at_5"]
        and row["mrr_at_5"] >= thresholds["min_mrr_at_5"]
        and row["answer_accuracy"] >= thresholds["min_answer_accuracy"]
        and row["hallucination_rate"] <= thresholds["max_hallucination_rate"]
        for row in rows_to_check
    )
    if thresholds.get("require_rerank_beats_simple"):
        simple = summaries.get("simple")
        if simple is None:
            passed = passed
        else:
            passed = passed and (
                best_row["retrieval_hit_at_5"] > simple["retrieval_hit_at_5"]
                or best_row["answer_accuracy"] > simple["answer_accuracy"]
                or best_row["mrr_at_5"] > simple["mrr_at_5"]
            )
    return passed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["simple", "semantic", "hybrid", "rerank"])
    parser.add_argument("--thresholds", default="eval/thresholds.json")
    parser.add_argument("--run-name", help="Unique report folder name; a numbered name is generated by default.")
    parser.add_argument("--use-llm", action="store_true", help="Enable Groq/OpenAI generation for this evaluation.")
    args = parser.parse_args()
    settings = get_settings()
    settings.rag_use_llm = args.use_llm
    report, _ = run_evaluation(args.methods, args.thresholds, settings)
    report_path = write_reports(report, args.run_name)
    passed = enforce_gate(report)
    print(f"Saved immutable evaluation report: {report_path}")
    print("RAG quality gate: PASS" if passed else "RAG quality gate: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
