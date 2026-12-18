"""Quantitative evaluation harness against all 23 questions in evaluation-questions.pdf."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from aegis_kg.models import KnowledgeStore, QueryStatus
from aegis_kg.query import AegisQueryEngine


GOLD_PATH = Path(__file__).parent / "gold_standard.json"


def run_evaluation(
    store: KnowledgeStore,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    engine = AegisQueryEngine(store)

    per_question: list[dict[str, Any]] = []

    tp_abstain = fp_abstain = fn_abstain = tn_abstain = 0
    answerable_fact_recalls: list[float] = []
    citation_hits = 0
    citation_total = 0
    conflict_hits = 0
    conflict_total = 0
    er_hits = 0
    er_total = 0
    latencies: list[float] = []

    for item in gold:
        qid = item["id"]
        question = item["question"]
        resp = engine.query(question)
        latencies.append(resp.latency_ms)

        ans_lower = resp.answer.lower()
        patterns = item["required_patterns"]
        matched_patterns = [p for p in patterns if re.search(p, ans_lower, re.I)]
        fact_recall = len(matched_patterns) / len(patterns) if patterns else 1.0

        cited_files = {ev.rel_path for ev in resp.evidence}
        expected_sources = item["expected_sources"]
        missing_sources = [s for s in expected_sources if s not in cited_files]
        source_ok = len(missing_sources) == 0

        is_abstained = resp.status == QueryStatus.UNDETERMINED
        expect_abstain = item["expected_answerability"] == "unanswerable"

        if expect_abstain and is_abstained:
            tp_abstain += 1
        elif not expect_abstain and is_abstained:
            fp_abstain += 1
        elif expect_abstain and not is_abstained:
            fn_abstain += 1
        else:
            tn_abstain += 1

        if not expect_abstain:
            answerable_fact_recalls.append(fact_recall)

        if expected_sources:
            citation_total += 1
            if source_ok:
                citation_hits += 1

        conflict_ok = True
        if item["expects_conflict_or_version"]:
            conflict_total += 1
            conflict_ok = len(resp.conflicts_and_versions) > 0 and resp.status in {
                QueryStatus.VERSION_CONDITIONAL,
                QueryStatus.ANSWERED_WITH_CONFLICTS,
            }
            if conflict_ok:
                conflict_hits += 1

        passed = (
            fact_recall == 1.0
            and source_ok
            and (is_abstained == expect_abstain)
            and conflict_ok
        )

        if item["category"] == "entity_resolution":
            er_total += 1
            if passed:
                er_hits += 1

        per_question.append(
            {
                "id": qid,
                "category": item["category"],
                "question": question,
                "status": resp.status.value,
                "confidence_score": resp.confidence_score,
                "fact_recall": round(fact_recall, 3),
                "matched_patterns": len(matched_patterns),
                "total_patterns": len(patterns),
                "source_ok": source_ok,
                "missing_sources": missing_sources,
                "cited_sources": sorted(cited_files),
                "conflict_ok": conflict_ok,
                "abstained": is_abstained,
                "expected_abstain": expect_abstain,
                "passed": passed,
                "latency_ms": resp.latency_ms,
                "answer": resp.answer,
                "undetermined_or_gaps": resp.undetermined_or_gaps,
            }
        )

    abst_prec = tp_abstain / max(1, tp_abstain + fp_abstain)
    abst_rec = tp_abstain / max(1, tp_abstain + fn_abstain)
    abst_f1 = (2 * abst_prec * abst_rec / (abst_prec + abst_rec)) if (abst_prec + abst_rec) > 0 else 0.0

    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    summary = {
        "total_questions": len(gold),
        "questions_passed": sum(1 for r in per_question if r["passed"]),
        "overall_accuracy": round(sum(1 for r in per_question if r["passed"]) / len(gold), 4),
        "answerable_mean_fact_recall": round(
            sum(answerable_fact_recalls) / max(1, len(answerable_fact_recalls)), 4
        ),
        "provenance_citation_hit_rate": round(citation_hits / max(1, citation_total), 4),
        "conflict_and_version_surface_rate": round(conflict_hits / max(1, conflict_total), 4),
        "entity_resolution_accuracy": round(er_hits / max(1, er_total), 4),
        "abstention_precision": round(abst_prec, 4),
        "abstention_recall": round(abst_rec, 4),
        "abstention_f1": round(abst_f1, 4),
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
        "by_category": {},
    }

    cats = sorted({r["category"] for r in per_question})
    for cat in cats:
        sub = [r for r in per_question if r["category"] == cat]
        summary["by_category"][cat] = {
            "total": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "accuracy": round(sum(1 for r in sub if r["passed"]) / len(sub), 4),
        }

    report = {"summary": summary, "ingestion_stats": store.stats.model_dump() if store.stats else {}, "results": per_question}

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "eval_report.md").write_text(_format_markdown_report(report), encoding="utf-8")

    return report


def _format_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Aegis Series-7 HCS — Quantitative Evaluation Report",
        "",
        "## Aggregate Metrics (23/23 Evaluation Questions)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Questions Passed | {s['questions_passed']} / {s['total_questions']} ({s['overall_accuracy']*100:.1f}%) |",
        f"| Answerable Key-Fact Recall (Q1–Q18) | {s['answerable_mean_fact_recall']*100:.1f}% |",
        f"| Provenance Citation Hit Rate | {s['provenance_citation_hit_rate']*100:.1f}% |",
        f"| Conflict & Version-Scope Surface Rate | {s['conflict_and_version_surface_rate']*100:.1f}% |",
        f"| Entity Resolution Accuracy | {s['entity_resolution_accuracy']*100:.1f}% |",
        f"| Gap / Abstention Precision (Q19–Q23) | {s['abstention_precision']*100:.1f}% |",
        f"| Gap / Abstention Recall (Q19–Q23) | {s['abstention_recall']*100:.1f}% |",
        f"| Gap / Abstention F1 | {s['abstention_f1']*100:.1f}% |",
        f"| Mean / P95 Query Latency | {s['mean_latency_ms']} ms / {s['p95_latency_ms']} ms |",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Passed | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in s["by_category"].items():
        lines.append(f"| {cat} | {stats['passed']} | {stats['total']} | {stats['accuracy']*100:.1f}% |")
    lines.extend(["", "## Per-Question Results", "", "| ID | Category | Status | Fact Recall | Sources OK | Passed |", "|---|---|---|---:|:---:|:---:|"])
    for r in report["results"]:
        lines.append(
            f"| {r['id']} | {r['category']} | {r['status']} | {r['fact_recall']*100:.0f}% | {'YES' if r['source_ok'] else 'NO'} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"
