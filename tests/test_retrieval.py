from __future__ import annotations

from rag_agent.config import Settings
from rag_agent.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag_agent.store import InMemoryRAGStore
from rag_agent.schemas import RetrievedChunk


def chunk(
    chunk_id: str,
    source_name: str,
    fused_score: float = 0.1,
    vector_score: float | None = None,
    lexical_score: float | None = None,
):
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=chunk_id,
        source_name=source_name,
        content="content",
        fused_score=fused_score,
        vector_score=vector_score,
        lexical_score=lexical_score,
    )


def test_rrf_boosts_overlap():
    first = [chunk("a", "a.md", vector_score=0.9), chunk("b", "b.md", vector_score=0.8)]
    second = [chunk("a", "a.md", lexical_score=0.7), chunk("c", "c.md", lexical_score=0.6)]
    fused = reciprocal_rank_fusion([first, second])
    assert fused[0].chunk_id == "a"
    assert fused[0].vector_score == 0.9
    assert fused[0].lexical_score == 0.7


def test_weighted_rrf_can_prefer_lexical_signal():
    dense = [chunk("dense", "dense.md", vector_score=0.9)]
    lexical = [chunk("lexical", "lexical.md", lexical_score=2.0)]
    fused = reciprocal_rank_fusion([dense, lexical], weights=[0.8, 1.2])
    assert fused[0].chunk_id == "lexical"


def test_in_memory_retrieval_reports_elapsed_time_without_database_time(monkeypatch):
    ticks = iter([1.0, 1.002, 1.005, 1.006])
    monkeypatch.setattr("rag_agent.retrieval.time.perf_counter", lambda: next(ticks))
    retriever = HybridRetriever(InMemoryRAGStore(), settings=Settings.model_construct())
    chunks, metrics = retriever.retrieve("workspace", "question", [0.0] * 256)
    assert chunks == []
    assert 1.9 < metrics["dense_ms"] < 2.1
    assert 2.9 < metrics["sparse_ms"] < 3.1
    assert 5.9 < metrics["retrieval_ms"] < 6.1
    assert metrics["db_ms"] == 0.0
