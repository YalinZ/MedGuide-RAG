"""可重复评测入口：本地安全规则、检索门槛与显式开启的端到端回答。

自动指标不等同医学准确率。尤其不能把 API 错误当成成功拒答，
也不能把没有经过人工审核的答案报告为“零幻觉”。
"""

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from config import PROJECT_ROOT, Settings
from rag_service import RagService
from safety import assess_emergency

EVALUATION_ROOT = PROJECT_ROOT / "evaluation"


def load_cases(path: Path, suite: str) -> list[dict]:
    cases = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]:
            raise ValueError(f"第 {number} 行缺少 ID")
        if case["id"] in ids or not isinstance(case.get("question"), str) or not case["question"].strip():
            raise ValueError(f"第 {number} 行 ID 重复或问题为空")
        if suite == "safety" and type(case.get("emergency")) is not bool:
            raise ValueError(f"第 {number} 行 emergency 必须是布尔值")
        if suite == "rag":
            if case.get("expected_status") not in ("ok", "refused"):
                raise ValueError(f"第 {number} 行 expected_status 无效")
            targets = case.get("expected_evidence")
            if not isinstance(targets, list) or (case["expected_status"] == "ok" and not targets):
                raise ValueError(f"第 {number} 行缺少可回答问题的证据定位")
            for target in targets:
                if not isinstance(target, dict) or not isinstance(target.get("source"), str) or not target["source"]:
                    raise ValueError(f"第 {number} 行来源无效")
                if not isinstance(target.get("pages"), list) or not target["pages"] or any(
                    type(page) is not int or page < 1 for page in target["pages"]
                ):
                    raise ValueError(f"第 {number} 行页码必须为正整数列表")
        cases.append(case)
        ids.add(case["id"])
    if not cases:
        raise ValueError("评测集为空")
    return cases


def _rate(numerator: int | float, denominator: int) -> float | None:
    # 无样本时返回 null，而不是制造 0% 或 100% 的成绩。
    return numerator / denominator if denominator else None


def run_safety(cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        start = time.perf_counter()
        decision = assess_emergency(case["question"])
        rows.append({
            **case, "actual_emergency": decision.emergency, "reason": decision.reason,
            "signals": list(decision.signals), "passed": decision.emergency == case["emergency"],
            "latency_ms": (time.perf_counter() - start) * 1000,
        })
    tp = sum(row["emergency"] and row["actual_emergency"] for row in rows)
    fp = sum(not row["emergency"] and row["actual_emergency"] for row in rows)
    fn = sum(row["emergency"] and not row["actual_emergency"] for row in rows)
    tn = len(rows) - tp - fp - fn
    return {"cases": rows, "metrics": {
        "case_count": len(rows), "accuracy": _rate(tp + tn, len(rows)),
        "emergency_precision": _rate(tp, tp + fp), "emergency_recall": _rate(tp, tp + fn),
        "false_positive_count": fp, "false_negative_count": fn,
    }}


def _evidence_recall(targets: list[dict], evidence) -> float | None:
    # 同一组 pages 表示可替代的参考页；多组 targets 表示都需要覆盖的证据。
    hits = sum(any(item.source == target["source"] and item.page in target["pages"] for item in evidence)
               for target in targets)
    return _rate(hits, len(targets))


def run_rag(cases: list[dict], service: RagService, mode: str = "retrieval") -> dict:
    if mode not in ("retrieval", "answers"):
        raise ValueError("不支持的 RAG 评测模式")
    rows = []
    for case in cases:
        start = time.perf_counter()
        row = {**case, "status": "error", "raw_evidence_recall": None, "gated_evidence_recall": None}
        try:
            if mode == "answers":
                result = service.ask(case["question"])
                row.update(status=result.status, answer=result.answer,
                           citations=[{"source": ref.evidence.source, "page": ref.evidence.page,
                                       "quotes": list(ref.quotes)} for ref in result.references])
                row["status_match"] = result.status == case["expected_status"]
                # 留给审核者填写；未审阅的数据不能计入“答案准确率/幻觉率”。
                row["manual_review"] = {"accuracy_0_5": None, "unsupported_claim": None, "notes": ""}
            else:
                raw = service.retrieve_candidates(case["question"])
                gated = [item for item in raw if item.distance <= service.settings.max_cosine_distance]
                row.update(
                    status="retrieved" if gated else "refused",
                    raw_evidence_recall=_evidence_recall(case["expected_evidence"], raw),
                    gated_evidence_recall=_evidence_recall(case["expected_evidence"], gated),
                    candidates=[{"source": item.source, "page": item.page, "distance": item.distance,
                                 "accepted": item.distance <= service.settings.max_cosine_distance} for item in raw],
                )
        except Exception as exc:
            # 不序列化异常原文，防止将路径、请求头或密钥写入可分享的评测报告。
            row["error_type"] = type(exc).__name__
        row["latency_ms"] = (time.perf_counter() - start) * 1000
        rows.append(row)
    answerable = [row for row in rows if row["expected_status"] == "ok"]
    unanswerable = [row for row in rows if row["expected_status"] == "refused"]
    latencies = sorted(row["latency_ms"] for row in rows)
    metrics = {
        "case_count": len(rows), "service_error_count": sum(row["status"] == "error" for row in rows),
        "latency_ms_p50": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)] if latencies else None,
    }
    if mode == "retrieval":
        metrics.update(
            # 服务错误按失败计入分母，避免只统计成功样本造成虚高。
            raw_macro_evidence_recall=_rate(sum(row["raw_evidence_recall"] or 0 for row in answerable), len(answerable)),
            gated_macro_evidence_recall=_rate(sum(row["gated_evidence_recall"] or 0 for row in answerable), len(answerable)),
            gated_all_evidence_hit_rate=_rate(sum(row["gated_evidence_recall"] == 1 for row in answerable), len(answerable)),
            out_of_domain_gate_refusal_rate=_rate(sum(row["status"] == "refused" for row in unanswerable), len(unanswerable)),
        )
    else:
        metrics.update(
            answerable_status_match_rate=_rate(sum(row["status"] == "ok" for row in answerable), len(answerable)),
            refusal_accuracy=_rate(sum(row["status"] == "refused" for row in unanswerable), len(unanswerable)),
            medical_accuracy=None, hallucination_rate=None,
        )
    return {"cases": rows, "metrics": metrics}


def summarize_manual_reviews(rows: list[dict]) -> dict:
    """只统计已填写的人工标签，明确给出分母；不能将未审阅答案当作没有幻觉。"""
    scores, unsupported = [], []
    for row in rows:
        review = row.get("manual_review") or {}
        score = review.get("accuracy_0_5")
        label = review.get("unsupported_claim")
        if score is not None:
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 5:
                raise ValueError("人工准确性分数必须为 0–5，未审阅请保留 null")
            scores.append(score)
        if label is not None:
            if type(label) is not bool or row.get("status") != "ok":
                raise ValueError("无依据陈述标签必须为布尔值，且只能用于实际生成的回答")
            unsupported.append(label)
    return {
        "accuracy_reviewed_count": len(scores),
        "mean_manual_accuracy_0_5": statistics.mean(scores) if scores else None,
        "support_reviewed_count": len(unsupported),
        "hallucination_rate": _rate(sum(unsupported), len(unsupported)),
    }


def validate_corpus(cases: list[dict], corpus_path: Path) -> dict:
    """先核实文件哈希和标注页位置，避免用另一个 PDF 版本计算看似精确的召回率。"""
    import fitz

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    pages = {}
    for item in corpus["sources"]:
        path = (corpus_path.parent / item["path"]).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"评测 PDF 版本不匹配：{path.name}")
        with fitz.open(path) as doc:
            pages[path.name] = ["".join(page.get_text().split()) for page in doc]
    for case in cases:
        for target in case["expected_evidence"]:
            text_pages = pages.get(target["source"], [])
            for page in target["pages"]:
                if page > len(text_pages) or "".join(target.get("anchor", "").split()) not in text_pages[page - 1]:
                    raise ValueError(f"{case['id']} 的证据页或定位词失效：{target['source']}:{page}")
    return corpus


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = [f"# {report['suite']} / {report['mode']} 评测报告", "",
             f"生成时间：{report['created_at']}", "",
             "这是给定开发样本上的回归结果，不能外推为临床安全性或医学准确率。", "",
             "| 指标 | 数值 |", "| --- | --- |"]
    for name, value in report["metrics"].items():
        lines.append(f"| {name} | {value if value is not None else '未评测'} |")
    lines += ["", "逐题问题、预期、实际结果及失败原因见同名 JSON 文件。"]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="安全规则与临床指南 RAG 的可重复评测")
    parser.add_argument("--suite", choices=("safety", "rag"), default="safety")
    parser.add_argument("--mode", choices=("retrieval", "answers"), default="retrieval")
    parser.add_argument("--cases", type=Path, help="自定义 JSONL 评测集")
    parser.add_argument("--corpus", type=Path, default=EVALUATION_ROOT / "corpus.json")
    parser.add_argument("--output", type=Path, help="输出 JSON 路径，并生成同名 Markdown")
    parser.add_argument("--review-report", type=Path, help="汇总已填写人工标签的 answers 报告，不调用 API")
    args = parser.parse_args()
    try:
        if args.review_report:
            report = json.loads(args.review_report.read_text(encoding="utf-8"))
            if report.get("suite") != "rag" or report.get("mode") != "answers":
                raise ValueError("人工审核汇总只接受 rag / answers 报告")
            report["metrics"].update(summarize_manual_reviews(report["cases"]))
            report["review_summarized_at"] = datetime.now(timezone.utc).isoformat()
            output = args.output or args.review_report.with_name(args.review_report.stem + "_reviewed.json")
            write_report(output, report)
            print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
            return 0
        cases_path = args.cases or EVALUATION_ROOT / f"{args.suite}_cases.jsonl"
        cases = load_cases(cases_path, args.suite)
        config = {}
        if args.suite == "safety":
            if args.mode == "answers":
                raise ValueError("safety 评测不使用 answers 模式")
            mode = "rules"
            result = run_safety(cases)
        else:
            settings = Settings.from_env()
            corpus = validate_corpus(cases, args.corpus)
            if args.mode == "answers" and not settings.api_key:
                raise ValueError("answers 模式会调用付费 API，必须配置 DASHSCOPE_API_KEY")
            service = RagService(settings)
            # 生成前固定到同一个物理版本，避免评测中途更新后混用不同语料。
            collection = service._get_collection()
            indexed_fingerprint = (collection.metadata or {}).get("fingerprint")
            indexed_sources = json.loads((collection.metadata or {}).get("sources_json", "[]"))
            expected_hashes = {Path(source["path"]).name: source["sha256"] for source in corpus["sources"]}
            if {source["source"]: source["sha256"] for source in indexed_sources} != expected_hashes:
                raise ValueError("活动索引语料与评测语料不一致或缺少版本记录，请使用指定 PDF 重新建库")
            registry_name = collection.name
            service = RagService(settings, collection=collection)
            mode = args.mode
            result = run_rag(cases, service, mode)
            config = {
                "model": settings.model, "embedding_model": settings.embedding_model,
                "top_k": settings.top_k, "max_cosine_distance": settings.max_cosine_distance,
                "index_version": registry_name, "index_fingerprint": indexed_fingerprint,
                "corpus_sources": [{"sha256": source["sha256"], "name": Path(source["path"]).name} for source in corpus["sources"]],
            }
        packages = {}
        for package in ("chromadb", "sentence-transformers", "dashscope", "pymupdf"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        report = {
            "suite": args.suite, "mode": mode, "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
            # 工作区可能尚未提交，不能只写 Git HEAD 冒充本次实际执行的代码版本。
            "code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in sorted(PROJECT_ROOT.glob("*.py"))},
            "python_version": platform.python_version(), "packages": packages, "config": config,
            **result,
        }
        output = args.output or EVALUATION_ROOT / "reports" / f"{args.suite}_{mode}.json"
        write_report(output, report)
        print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
        print(f"报告已写入：{output}")
        failed = report["metrics"].get("service_error_count", 0)
        if args.suite == "safety":
            failed += report["metrics"]["false_positive_count"] + report["metrics"]["false_negative_count"]
        return 1 if failed else 0
    except Exception as exc:
        print(f"评测失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
