import pytest
from fastapi.testclient import TestClient

from backend.api import main


# TestClient is intentionally not used as a context manager.
# This avoids running the real FastAPI lifespan (model/index loading).
client = TestClient(main.app)


@pytest.fixture
def ready_api(monkeypatch):
    """Prepare a lightweight API state and mock expensive RAG components."""
    monkeypatch.setattr(main.app.state, "rag_ready", True, raising=False)
    monkeypatch.setattr(main.app.state, "index", object(), raising=False)
    monkeypatch.setattr(main.app.state, "metadata", [], raising=False)
    monkeypatch.setattr(main.app.state, "embedding_model", object(), raising=False)
    monkeypatch.setattr(main.app.state, "bm25", object(), raising=False)
    monkeypatch.setattr(main.app.state, "reranker", object(), raising=False)

    retrieved_chunks = [
        {
            "source": "Cedarline_Analytics_Test_Policy_Handbook (1).pdf",
            "page_number": 4,
            "text": "Professional development allowance is INR 30,000 per financial year.",
            "faiss_score": 0.91,
            "bm25_score": 5.2,
            "rrf_score": 0.03,
            "rerank_score": 0.88,
        }
    ]

    monkeypatch.setattr(
        main,
        "hybrid_search",
        lambda *args, **kwargs: retrieved_chunks,
    )
    monkeypatch.setattr(
        main,
        "rerank_results",
        lambda query, results, reranker, top_k: results,
    )

    return retrieved_chunks


@pytest.fixture
def conflict_report():
    return (
        "NUMERICAL CONFLICT\n\n"
        "Different monetary values were found in the documents.\n\n"
        "Document 1:\n"
        "Answer: INR 25,000\n"
        "Source: IntelliSearch_Test_Employee_Handbook.pdf\n"
        "Pages: 4\n\n"
        "Document 2:\n"
        "Answer: INR 30,000\n"
        "Source: Cedarline_Analytics_Test_Policy_Handbook (1).pdf\n"
        "Pages: 4\n\n"
        "Document 3:\n"
        "Answer: INR 20,000\n"
        "Source: company_policy.pdf\n"
        "Pages: 4\n"
    )


def test_ask_returns_authority_resolved_answer(
    ready_api, monkeypatch, conflict_report
):
    recommendation = {
        "status": "Approved",
        "recommended_document": "Cedarline_Analytics_Test_Policy_Handbook (1).pdf",
        "authority_label": "Official Policy",
        "priority": 1,
        "version": "1.0",
        "approved_by": "HR Admin",
        "effective_date": "2026-01-01",
        "expiry_date": "2027-12-31",
    }
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda query, chunks, conflict_chunks=None: conflict_report,
)   
    monkeypatch.setattr(
        main,
        "build_authority_recommendation",
        lambda answer, metadata: recommendation,
    )

    response = client.post(
        "/ask",
        json={"query": "What is the professional development allowance?"},
    )

    assert response.status_code == 200
    body = response.json()

    assert body["question"] == "What is the professional development allowance?"
    assert "Recommended answer: INR 30,000" in body["answer"]
    assert "Selected document: Cedarline_Analytics_Test_Policy_Handbook (1).pdf" in body["answer"]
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
                "source": "IntelliSearch_Test_Employee_Handbook.pdf",
                "display_name": "IntelliSearch_Test_Employee_Handbook.pdf",
                "authority_label": "Employee Handbook",
                "priority": 1,
                "status": "Approved",
            },
            {
                "source": "Cedarline_Analytics_Test_Policy_Handbook (1).pdf",
                "display_name": "Cedarline_Analytics_Test_Policy_Handbook (1).pdf",
                "authority_label": "Official Policy",
                "priority": 1,
                "status": "Approved",
            },
        ],
    }

    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda query, chunks, conflict_chunks=None: conflict_report,
)
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda query, chunks, conflict_chunks=None: conflict_report,
    )
    monkeypatch.setattr(
        main,
        "build_authority_recommendation",
        lambda answer, metadata: recommendation,
    )

    response = client.post("/ask", json={"query": "What is the allowance?"})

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

    monkeypatch.setattr(
    main,
    "generate_answer",
    lambda query, chunks, conflict_chunks=None: conflict_report,
)
    monkeypatch.setattr(
        main,
        "build_authority_recommendation",
        lambda answer, metadata: recommendation,
    )

    response = client.post("/ask", json={"query": "What is the allowance?"})

    assert response.status_code == 200
    body = response.json()

    assert "NUMERICAL CONFLICT" in body["answer"]
    assert "INR 25,000" in body["answer"]
    assert "INR 30,000" in body["answer"]
    assert "AUTHORITY-BASED RESOLUTION" not in body["answer"]
    assert body["authority_recommendation"]["status"] == "no_eligible_document"


def test_ask_returns_no_information_when_retrieval_is_empty(
    ready_api, monkeypatch
):
    monkeypatch.setattr(main, "hybrid_search", lambda *args, **kwargs: [])

    response = client.post("/ask", json={"query": "Unrelated question"})

    assert response.status_code == 200
    assert response.json()["answer"] == "No relevant information found."
    assert response.json()["sources"] == []
    assert response.json()["authority_recommendation"] is None


def test_ask_rejects_blank_question(ready_api):
    response = client.post("/ask", json={"query": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty"


def test_ask_returns_503_when_rag_is_not_ready(monkeypatch):
    monkeypatch.setattr(main.app.state, "rag_ready", False, raising=False)

    response = client.post("/ask", json={"query": "What is the allowance?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG pipeline is not ready"


def test_ask_returns_500_when_retrieval_raises_an_error(
    ready_api, monkeypatch
):
    def raise_error(*args, **kwargs):
        raise RuntimeError("simulated retrieval failure")

    monkeypatch.setattr(main, "hybrid_search", raise_error)

    response = client.post("/ask", json={"query": "What is the allowance?"})

    assert response.status_code == 500
    assert "simulated retrieval failure" in response.json()["detail"]
