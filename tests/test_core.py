"""Offline unit tests for Maritime GraphRAG corpus, benchmark data, and ensemble logic."""
from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app as graphrag_app
from ingest.generate_corpus import COMPANIES, INCIDENTS, PORTS, REGULATIONS, VESSELS, build_articles, build_benchmark


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_synthetic_corpus_generation_is_deterministic_and_populated():
    articles_a = build_articles(random.Random(7))
    articles_b = build_articles(random.Random(7))

    assert articles_a == articles_b
    assert len(articles_a) >= 40
    assert any(a["relations"] for a in articles_a)
    assert any(not a["relations"] for a in articles_a)


def test_benchmark_qa_contains_multi_hop_questions_and_valid_answers():
    qa = build_benchmark()

    assert len(qa) >= 20
    hops = {item["hops"] for item in qa}
    assert {1, 2, 3}.issubset(hops)
    for item in qa:
        assert item["question"]
        assert isinstance(item["gold_answers"], list) and len(item["gold_answers"]) >= 1
        assert item["hop_chain"]


def test_committed_data_artifacts_match_generator_entities():
    entities_path = REPO_ROOT / "data" / "corpus" / "entities.json"
    qa_path = REPO_ROOT / "data" / "benchmark" / "qa_benchmark.json"

    entities = json.loads(entities_path.read_text(encoding="utf-8"))
    qa = json.loads(qa_path.read_text(encoding="utf-8"))

    assert entities["companies"] == COMPANIES
    assert len(entities["vessels"]) == len(VESSELS)
    assert entities["ports"] == PORTS
    assert len(entities["regulations"]) == len(REGULATIONS)
    assert len(entities["incidents"]) == len(INCIDENTS)
    assert len(qa) == len(build_benchmark())


def test_judge_select_handles_empty_and_single_candidate_without_llm():
    empty_res = {
        "vector": {"context": "", "empty": True, "error": None},
        "vectorcypher": {"context": "", "empty": True, "error": None},
        "text2cypher": {"context": "", "empty": True, "error": None},
    }
    choice_empty = graphrag_app.judge_select("질문", empty_res)
    assert choice_empty["method"] == graphrag_app.FALLBACK_METHOD
    assert choice_empty["scores"] is None

    single_res = {
        **empty_res,
        "text2cypher": {"context": "한서해운", "empty": False, "error": None},
    }
    choice_single = graphrag_app.judge_select("질문", single_res)
    assert choice_single["method"] == "text2cypher"


def test_judge_select_parses_llm_verdict_and_falls_back_on_invalid_output(monkeypatch):
    results = {
        "vector": {"context": "chunk A", "empty": False, "error": None},
        "vectorcypher": {"context": "chunk A + graph", "empty": False, "error": None},
        "text2cypher": {"context": "rows", "empty": False, "error": None},
    }

    class FakeLLM:
        def __init__(self, content: str):
            self._content = content

        def invoke(self, _prompt: str):
            return SimpleNamespace(content=self._content)

    monkeypatch.setattr(
        graphrag_app,
        "llm",
        FakeLLM('```json\n{"scores": {"vector": 4, "vectorcypher": 9, "text2cypher": 6}, "best": "vectorcypher", "reason": "grounded"}\n```'),
    )
    picked = graphrag_app.judge_select("원인 분석", results)
    assert picked["method"] == "vectorcypher"
    assert picked["scores"]["vectorcypher"] == 9

    monkeypatch.setattr(graphrag_app, "llm", FakeLLM("not-valid-json"))
    fallback = graphrag_app.judge_select("원인 분석", results)
    assert fallback["method"] == graphrag_app.FALLBACK_METHOD
    assert fallback["scores"] is None


def test_api_health_and_uninitialized_guards(monkeypatch):
    monkeypatch.setattr(graphrag_app, "driver", None)
    monkeypatch.setattr(graphrag_app, "llm", None)
    monkeypatch.setattr(graphrag_app, "RETRIEVERS", {})
    monkeypatch.setattr(graphrag_app, "initialize_graphrag", lambda: False)

    with TestClient(graphrag_app.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "unhealthy"

        stats_res = client.get("/stats")
        assert stats_res.status_code == 503

        search_res = client.post("/search", json={"query": "충돌 사고"})
        assert search_res.status_code == 503


def test_search_endpoint_filters_placeholder_sources_with_mocked_ensemble(monkeypatch):
    monkeypatch.setattr(graphrag_app, "RETRIEVERS", {"vector": object()})
    monkeypatch.setattr(graphrag_app, "llm", object())
    monkeypatch.setattr(graphrag_app, "initialize_graphrag", lambda: True)
    monkeypatch.setattr(graphrag_app, "build_subgraph", lambda _text: None)
    monkeypatch.setattr(
        graphrag_app,
        "ensemble_search",
        lambda _q: (
            json.dumps({
                "sections": [{
                    "title": "분석 결과",
                    "content": "요약 내용",
                    "sources": [
                        {"title": "Placeholder", "verdict_no": "재결번호", "summary": "skip"},
                        {"title": "부산항 충돌", "verdict_no": "BS2025-001", "court": "부산해심", "category": "충돌", "date": "2025-03-01", "summary": "경계 소홀"},
                    ],
                }]
            }),
            "context",
            {"method": "vectorcypher", "reason": "best", "scores": {"vectorcypher": 9}, "errors": None},
        ),
    )

    with TestClient(graphrag_app.app) as client:
        res = client.post("/search", json={"query": "부산항 충돌"})

    assert res.status_code == 200
    body = res.json()
    assert len(body["sources"]) == 1
    assert body["sources"][0]["title"] == "부산항 충돌"
    assert body["sections"][0]["sourceIds"] == [1]
    assert body["retrieval"]["method"] == "vectorcypher"
