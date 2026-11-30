"""Offline evaluation over the golden set.

    uv run python -m tests.eval.run_eval              # deterministic + Ragas LLM metrics
    uv run python -m tests.eval.run_eval --skip-llm   # deterministic only — free, CI-safe
    uv run python -m tests.eval.run_eval --limit 5    # smoke run
    uv run python -m tests.eval.run_eval --golden my.jsonl  # your own questions: {"question", "category"} per line
    uv run python -m tests.eval.run_eval --no-cache   # call the LLM every time, so every call is timed

Exits 1 when any metric violates its gate: tests/eval/thresholds.json, or the golden set's floors.json entry.
"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache

from agent.config import get_agent_config
from agent.graph import build_graph
from db.client import create_pool
from db.repositories.documents import DocumentRepository
from db.repositories.embeddings import EmbeddingRepository
from embeddings.upkeep import check_ready
from evaluation.judge import judge_model_name
from settings import get_settings
from tests.eval import deterministic, ragas_metrics, report
from tests.eval.dataset import GOLDEN_PATH, load_golden
from tests.eval.runner import RunResult, run_all
from tests.eval.thresholds import check_thresholds, target

# Keyed by prompt + model params: a rerun only calls the LLM where its inputs changed. Delete it to resample.
_LLM_CACHE = Path(__file__).parent / "results" / "llm_cache.sqlite"


def _deterministic(results: list[RunResult]) -> dict[str, Any]:
    return {
        "retrieval": deterministic.retrieval(results),
        "grader_threshold_sweep": deterministic.grader(results),
        "citations": deterministic.citations(results),
        "routing": deterministic.routing(results),
        "operational": deterministic.operational(results),
    }


def _generator(models: dict[str, str]) -> str:
    """LLM_MODEL, then each --model node override, e.g. "web-rag-llm, reason=web-rag-llm-ft"."""
    return ", ".join([get_settings().llm_model, *(f"{node}={m}" for node, m in models.items())])


async def main(skip_llm: bool, limit: int | None, golden: Path, cache: bool, models: dict[str, str]) -> int:
    rows = load_golden(golden)[:limit]
    if cache:  # cached answers come back instantly and untimed, so the serving numbers cover only uncached calls
        _LLM_CACHE.parent.mkdir(exist_ok=True)
        set_llm_cache(SQLiteCache(database_path=str(_LLM_CACHE)))
    pool = await create_pool()
    try:
        repo = DocumentRepository(pool)
        await check_ready(EmbeddingRepository(pool))  # a half-backfilled encoder would score as bad retrieval
        results = await run_all(build_graph(get_agent_config(), repo), repo, rows, models)
    finally:
        await pool.close()

    full: dict[str, Any] = {
        "meta": report.meta(len(rows), None if skip_llm else judge_model_name(), _generator(models),
                            get_settings().embedder, golden.name),
        "deterministic": _deterministic(results),
    }
    scores: ragas_metrics.PerQuestion = {}
    if not skip_llm:
        full["llm"], scores = await ragas_metrics.run(results)

    violations = check_thresholds(full)
    path = report.write(full, results, violations, scores)
    print(f"Full results → {path}")
    gaps = check_thresholds(full, target())
    if gaps != violations:  # floors in use: show how far this set still is from the target
        print("Below target (not failing):\n" + "\n".join(f"- {g}" for g in gaps if g not in violations))
    return 1 if violations else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("tests.eval").setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--model", action="append", default=[], metavar="NODE=MODEL",
                        help="this graph node's model instead of LLM_MODEL, e.g. reason=web-rag-llm-ft; repeatable")
    args = parser.parse_args()
    models = dict(m.split("=", 1) for m in args.model)
    sys.exit(asyncio.run(main(args.skip_llm, args.limit, args.golden, not args.no_cache, models)))
