import pytest
from fastapi.testclient import TestClient

from backend.api import main

client = TestClient(main.app)

CEDAR = "Cedarline_Analytics_Test_Policy_Handbook (1).pdf"
CEDAR_HR = "Cedarline_Employee_Handbook.pdf"
CEDAR_POLICY = "Cedarline_Allowance_Policy.pdf"
QUESTION = "What is the professional development allowance at Cedarline?"


def chunk(source, text, page=4):
    return {
        "source": source,
        "page_number": page,
        "text": text,
        "faiss_score": 0.91,
        "bm25_score": 5.2,
        "rrf_score": 0.03,
        "rerank_score": 0.88,
    }


@pytest.fixture
def ready_api(monkeypatch):
    retrieved_chunks = [
        chunk(CEDAR, "Professional development allowance is INR 30,000 per financial year.")
    ]
    monkeypatch.setitem(main.app.state._state, "rag_ready", True)
    monkeypatch.setitem(main.app.state._state, "index", object())
    # Metadata must contain a recognized company for scope resolution.
    monkeypatch.setitem(main.app.state._state, "metadata", retrieved_chunks)
    monkeypatch.setitem(main.app.state._state, "embedding_model", object())
    monkeypatch.setitem(main.app.state._state, "bm25", object())
    monkeypatch.setitem(main.app.state._state, "reranker", object())
    monkeypatch.setattr(main, "hybrid_search", lambda *args, **kwargs: retrieved_chunks)
    monkeypatch.setattr(
        main, "rerank_results",
        lambda query, results, reranker, top_k: results,
    )
    return retrieved_chunks


@pytest.fixture
def conflict_report():
    # All documents belong to the same fictional company.
    return (
        "NUMERICAL CONFLICT\n\n"
        "Different monetary values were found in the documents.\n\n"
        "Document 1:\nAnswer: INR 25,000\n"
        f"Source: {CEDAR_HR}\nPages: 4\n\n"
        "Document 2:\nAnswer: INR 30,000\n"
        f"Source: {CEDAR}\nPages: 4\n\n"
        "Document 3:\nAnswer: INR 20,000\n"
        f"Source: {CEDAR_POLICY}\nPages: 4\n"
    )


def mock_answer(monkeypatch, conflict_report):
    monkeypatch.setattr(
        main, "generate_answer",
        lambda query, chunks, conflict_chunks=None: conflict_report,
    )


def test_ask_returns_authority_resolved_answer(ready_api, monkeypatch, conflict_report):
    recommendation = {
        "status": "Approved",
        "recommended_document": CEDAR,
        "authority_label": "Official Policy",
        "priority": 1,
        "version": "1.0",
        "approved_by": "HR Admin",
        "effective_date": "2026-01-01",
        "expiry_date": "2027-12-31",
    }
    mock_answer(monkeypatch, conflict_report)
    monkeypatch.setattr(
        main, "build_authority_recommendation",
        lambda answer, metadata: recommendation,
    )
    response = client.post("/ask", json={"query": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == QUESTION
    assert "Recommended answer: INR 30,000" in body["answer"]
    assert f"Selected document: {CEDAR}" in body["answer"]
    assert "AUTHORITY-BASED RESOLUTION" in body["answer"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["page_number"] == 4
    assert body["authority_recommendation"]["priority"] == 1


def test_ask_reports_ambiguity_without_selecting_a_value(
    ready_api, monkeypatch, conflict_report
):
    recommendation = {
        "status": "ambiguous",
        "message": "Two approved documents share the highest priority.",
        "candidates": [
            {
                "source": CEDAR_HR,
                "display_name": CEDAR_HR,
                "authority_label": "Employee Handbook",
                "priority": 1,
                "status": "Approved",
            },
            {
                "source": CEDAR,
                "display_name": CEDAR,
                "authority_label": "Official Policy",
                "priority": 1,
                "status": "Approved",
            },
        ],
    }
    mock_answer(monkeypatch, conflict_report)
    monkeypatch.setattr(
        main, "build_authority_recommendation",
        lambda answer, metadata: recommendation,
    )
    response = client.post("/ask", json={"query": QUESTION})
    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "AUTHORITY STATUS: AMBIGUOUS" in answer
    assert "INR 25,000" in answer
    assert "INR 30,000" in answer
    assert "No single answer has been selected" in answer
    assert "Recommended answer:" not in answer


def test_ask_keeps_conflict_report_when_no_document_is_eligible(
    ready_api, monkeypatch, conflict_report
):
    recommendation = {
        "status": "no_eligible_document",
        "message": "No approved and currently effective document is eligible.",
        "candidates": [],
    }
    mock_answer(monkeypatch, conflict_report)
    monkeypatch.setattr(
        main, "build_authority_recommendation",
        lambda answer, metadata: recommendation,
    )
    response = client.post("/ask", json={"query": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert "NUMERICAL CONFLICT" in body["answer"]
    assert "INR 25,000" in body["answer"]
    assert "INR 30,000" in body["answer"]
    assert "AUTHORITY-BASED RESOLUTION" not in body["answer"]
    assert body["authority_recommendation"]["status"] == "no_eligible_document"


def test_ask_returns_no_information_when_retrieval_is_empty(ready_api, monkeypatch):
    monkeypatch.setattr(main, "hybrid_search", lambda *args, **kwargs: [])
    response = client.post("/ask", json={"query": "What is the Cedarline policy?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "No relevant information found for the selected company."
    assert response.json()["sources"] == []
    assert response.json()["authority_recommendation"] is None


def test_ask_rejects_blank_question(ready_api):
    response = client.post("/ask", json={"query": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty"


def test_ask_returns_503_when_rag_is_not_ready(monkeypatch):
    monkeypatch.setitem(main.app.state._state, "rag_ready", False)
    response = client.post("/ask", json={"query": QUESTION})
    assert response.status_code == 503
    assert response.json()["detail"] == "RAG pipeline is not ready"


def test_ask_returns_500_when_retrieval_raises_an_error(ready_api, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("simulated retrieval failure")

    monkeypatch.setattr(main, "hybrid_search", raise_error)
    response = client.post("/ask", json={"query": QUESTION})
    assert response.status_code == 500
    assert "simulated retrieval failure" in response.json()["detail"]


def test_ask_requests_clarification_for_multiple_companies(ready_api, monkeypatch):
    ready_api.append(
        chunk("Northwind_Employee_Handbook.pdf", "Northwind policy.")
    )

    def unexpected_retrieval(*args, **kwargs):
        pytest.fail("Retrieval must not run without resolved company scope")

    monkeypatch.setattr(main, "hybrid_search", unexpected_retrieval)
    response = client.post(
        "/ask", json={"query": "What is the professional development allowance?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert "Please specify one company" in body["answer"]
    assert body["sources"] == []
    assert body["authority_recommendation"] is None


def test_ask_filters_cross_company_retrieval(ready_api, monkeypatch):
    northwind = chunk("Northwind_Employee_Handbook.pdf", "Allowance INR 99,000.")
    ready_api.append(northwind)
    captured = {}

    def capture_answer(query, chunks, conflict_chunks=None):
        captured["chunks"] = chunks
        captured["conflict_chunks"] = conflict_chunks
        return "Cedarline answer."

    monkeypatch.setattr(main, "generate_answer", capture_answer)
    monkeypatch.setattr(main, "build_authority_recommendation", lambda *args: None)
    response = client.post("/ask", json={"query": QUESTION})
    assert response.status_code == 200
    assert response.json()["answer"] == "Cedarline answer."
    assert captured["chunks"]
    assert all("Cedarline" in c["source"] for c in captured["chunks"])
    assert all("Cedarline" in c["source"] for c in captured["conflict_chunks"])
    assert all("Cedarline" in s["source"] for s in response.json()["sources"])
