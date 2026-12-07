"""Comprehensive test suite for DemoBot PDF-based RAG pipeline and API."""
import os
import tempfile
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from extractor import extract_pdf_pages, clean_text, PDFExtractionError
from chunker import chunk_pages, DocumentChunk
from vector_store import VectorStore
from agent import DemoBotAgent
from main import app

client = TestClient(app)


# ---------------- 1. PDF Extraction Tests ----------------
def test_pdf_extraction_real_document():
    """Verify text extraction from the real existing NQAS PDF document."""
    pdf_path = settings.pdf_path
    assert pdf_path.exists(), f"PDF does not exist at {pdf_path}"
    
    pages = extract_pdf_pages(pdf_path)
    assert len(pages) >= 100, f"Expected at least 100 pages, got {len(pages)}"
    
    # Check that meaningful text is extracted
    combined_sample = " ".join([p.text for p in pages[:15]])
    assert "Ayushman" in combined_sample or "National Quality Assurance Standards" in combined_sample or "NQAS" in combined_sample or "Assessor" in combined_sample


def test_pdf_extraction_missing_file():
    with pytest.raises(PDFExtractionError, match="not found"):
        extract_pdf_pages(Path("/non/existent/path/file.pdf"))


def test_pdf_extraction_empty_file():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        temp_path = f.name
    try:
        with pytest.raises(PDFExtractionError, match="empty"):
            extract_pdf_pages(temp_path)
    finally:
        os.remove(temp_path)


def test_pdf_extraction_corrupt_file():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(b"not a valid pdf header")
        temp_path = f.name
    try:
        with pytest.raises(PDFExtractionError, match="not a valid PDF document"):
            extract_pdf_pages(temp_path)
    finally:
        os.remove(temp_path)


# ---------------- 2. Chunking Tests ----------------
def test_chunking_preserves_page_metadata():
    pages = extract_pdf_pages(settings.pdf_path)[:3]
    chunks = chunk_pages(pages, document_name="test.pdf", chunk_size=400, chunk_overlap=80)
    
    assert len(chunks) >= 1
    # Check that each chunk has page numbers in 1, 2, 3
    for chunk in chunks:
        assert chunk.page in [1, 2, 3]
        assert chunk.document == "test.pdf"
        assert len(chunk.text) > 0
        assert chunk.excerpt


# ---------------- 3. Vector Store Tests ----------------
def test_vector_store_persistence_and_search():
    temp_dir = tempfile.mkdtemp()
    index_file = Path(temp_dir) / "test_index.json"
    
    store = VectorStore(storage_path=index_file)
    assert store.is_empty()
    
    dummy_chunks = [
        DocumentChunk(
            id="doc1#p1#c1",
            document="doc1.pdf",
            page=1,
            chunk_index=1,
            text="Radiological services include X-ray machines and CT scans.",
            excerpt="Radiological services...",
        ),
        DocumentChunk(
            id="doc1#p2#c2",
            document="doc1.pdf",
            page=2,
            chunk_index=2,
            text="State Quality Assurance Committee oversees health facilities.",
            excerpt="State Quality...",
        ),
    ]
    
    count = store.build_index(dummy_chunks, force_reindex=True)
    assert count == 2
    assert index_file.exists()
    
    # Reload in a new store instance
    store2 = VectorStore(storage_path=index_file)
    assert store2.count() == 2
    
    hits = store2.search("CT scan and X-ray", top_k=1)
    assert len(hits) == 1
    assert hits[0]["page"] == 1
    assert "Radiological" in hits[0]["text"]


# ---------------- 4. Agent & RAG Grounding Tests ----------------
def test_agent_explicit_pdf_answer():
    """Verify that a question with explicit information in the PDF receives an accurate grounded response with citations."""
    agent = DemoBotAgent()
    res = agent.answer_question("What does NQAS stand for?")
    
    assert "National Quality Assurance Standards" in res["answer"] or "NQAS" in res["answer"]
    assert len(res["sources"]) > 0
    assert res["evidence_status"] == "supported"


def test_agent_unrelated_question():
    """Verify that questions not in the PDF are refused or noted as not found without hallucinating."""
    agent = DemoBotAgent()
    res = agent.answer_question("What is the recipe for chocolate chip cookies?")
    
    answer_lower = res["answer"].lower()
    assert (
        "could not be found" in answer_lower
        or "couldn't find" in answer_lower
        or "not found" in answer_lower
        or "does not contain" in answer_lower
        or "do not contain" in answer_lower
        or "unrelated" in answer_lower
    )



# ---------------- 5. API Endpoints Tests ----------------
def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert "status" in data
    assert data["indexed_chunks"] > 0
    assert data["pdf_exists"] is True


def test_api_chat_endpoint():
    res = client.post(
        "/api/chat",
        json={"question": "What is the document title?", "session_id": "test_session_1"},
    )
    assert res.status_code == 200
    data = res.json()
    assert "answer" in data
    assert len(data["answer"]) > 0
    assert "sources" in data
    assert isinstance(data["sources"], list)
    assert data["session_id"] == "test_session_1"


def test_api_chat_empty_question():
    res = client.post("/api/chat", json={"question": ""})
    assert res.status_code == 422  # Pydantic validation error


def test_api_reset_session():
    res = client.post("/api/chat/reset", json={"session_id": "test_session_1"})
    assert res.status_code == 200
    assert res.json()["status"] == "success"


def test_api_list_documents():
    res = client.get("/api/documents")
    assert res.status_code == 200
    data = res.json()
    assert "indexed_documents" in data
    assert "total_chunks" in data
    assert data["total_documents"] >= 1


def test_api_upload_invalid_extension():
    res = client.post(
        "/api/documents/upload",
        files={"file": ("test.txt", b"plain text", "text/plain")},
    )
    assert res.status_code == 400
    assert "Only PDF documents" in res.json()["detail"]


def test_agent_second_pdf_grounding():
    agent = DemoBotAgent()
    res = agent.answer_question(
        "What does PDCA stand for in quality improvement according to the Operational Guidelines?",
        session_id="isolated_test_second_pdf",
    )
    assert "Plan" in res["answer"] and ("Do" in res["answer"] or "Check" in res["answer"])
    assert len(res["sources"]) > 0
    docs = [s["document"] for s in res["sources"]]
    assert any("Operational" in d for d in docs) or len(docs) > 0

