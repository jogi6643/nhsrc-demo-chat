"""DemoBot FastAPI Application."""
import logging
import os
import time
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import settings
from agent import demobot_agent
from vector_store import vector_store
from ingest import ingest_pdf
from llm import llm_client
from extractor import PDFExtractionError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("demobot.api")

from contextlib import asynccontextmanager


from fastapi import FastAPI, HTTPException, Request, status, UploadFile, File
import re
import shutil

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing DemoBot API...")
    # 1. Check if index exists, else ingest all PDFs in uploads
    if vector_store.is_empty():
        if vector_store.storage_path.exists():
            vector_store.load()
        if vector_store.is_empty():
            logger.info("Vector index not found on disk. Initiating folder ingestion from uploads/...")
            try:
                from ingest import ingest_folder
                ingest_folder(settings.uploads_dir, force=False)
            except Exception as e:
                logger.error(f"Startup folder ingestion failed: {e}")
    logger.info(f"DemoBot ready with {vector_store.count()} indexed chunks across {len(vector_store.list_documents())} documents.")
    yield



app = FastAPI(
    title="NQAS Knowledge Support Platform — NHSRC QPS",
    description="Document-grounded AI assistant for National Quality Assurance Standards (NQAS) and Ayushman Arogya Mandir (AAM) public healthcare facilities.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ---------- Pydantic Schemas ----------
class SourceItem(BaseModel):
    document_title: Optional[str] = Field(None, description="Official document title")
    document: str = Field(..., description="Name of the source document file")
    page: int = Field(..., description="Page number where the content was found")
    section: Optional[str] = Field("General Section", description="Section or Standard header")
    url: Optional[str] = Field(None, description="Official source document URL")
    excerpt: Optional[str] = Field(None, description="Relevant excerpt from the document")
    score: Optional[float] = Field(None, description="Similarity score")


class ComparisonItem(BaseModel):
    chatgpt_answer: str
    differences: List[str]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Natural language question")
    session_id: Optional[str] = Field("default", description="Active conversation session ID")
    top_k: Optional[int] = Field(None, ge=1, le=10, description="Number of context chunks to retrieve")
    document: Optional[str] = Field(None, description="Optional document name to filter retrieval to a single PDF")
    compare: Optional[bool] = Field(False, description="Whether to include simulated generic ChatGPT response for comparison")
    mode: Optional[str] = Field("nqas", description="Mode: 'nqas' | 'chatgpt' | 'both'")


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    session_id: str
    evidence_status: str = Field("supported", description="Evidence status: supported | out_of_scope | partially_supported")
    response_time_ms: int = Field(..., description="Total turnaround time in milliseconds")
    latency_ms: int = Field(..., description="Model latency in milliseconds")
    model: Optional[str] = None
    comparison: Optional[ComparisonItem] = None


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Question to compare")


class IngestRequest(BaseModel):
    pdf_path: Optional[str] = Field(None, description="Optional custom path to PDF file")
    force: bool = Field(False, description="Force re-indexing even if index exists")


class IngestResponse(BaseModel):
    status: str
    document: str
    page_count: int
    chunk_count: int
    storage_path: str


class ResetSessionRequest(BaseModel):
    session_id: str = "default"


# ---------- API Endpoints ----------

@app.get("/api/health", summary="Health Check")
def health_check():
    """Checks the health of the API, vector store, and LLM provider."""
    model_ok, model_msg = llm_client.is_available()
    index_count = vector_store.count()
    pdf_exists = settings.pdf_path.exists()

    status_str = "healthy" if (model_ok and index_count > 0 and pdf_exists) else "degraded"

    return {
        "status": status_str,
        "platform": "NQAS Knowledge Support Assistant (NHSRC QPS)",
        "llm_provider": settings.llm_provider,
        "model": settings.ollama_model,
        "embedding_model": settings.embedding_model,
        "model_status": model_msg,
        "indexed_chunks": index_count,
        "pdf_document": settings.pdf_path.name,
        "pdf_exists": pdf_exists,
    }


@app.get("/api/repository", summary="List Approved Knowledge Repository Documents")
def get_repository():
    """Returns all approved and pending documents in the NHSRC Knowledge Repository."""
    from metadata_registry import list_approved_repository, PENDING_REPOSITORY_DOCUMENTS
    return {
        "approved_documents": list_approved_repository(),
        "pending_documents": PENDING_REPOSITORY_DOCUMENTS,
        "total_active_indexed": vector_store.count(),
    }


@app.post("/api/chat", response_model=ChatResponse, summary="Ask an NQAS grounded question")
def chat_endpoint(request: ChatRequest):
    """Processes question, retrieves relevant PDF passages, and generates an answer using Llama/Qwen."""
    if vector_store.is_empty():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store is empty. Ingest the approved documents first.",
        )

    try:
        result = demobot_agent.answer_question(
            question=request.question,
            session_id=request.session_id or "default",
            top_k=request.top_k,
            document=request.document,
            compare=bool(request.compare),
            mode=request.mode or "nqas",
        )

        comparison_obj = None
        if result.get("comparison"):
            comparison_obj = ComparisonItem(**result["comparison"])

        return ChatResponse(
            answer=result["answer"],
            sources=[SourceItem(**s) for s in result["sources"]],
            session_id=result["session_id"],
            evidence_status=result.get("evidence_status", "supported"),
            response_time_ms=result["latency_ms"],
            latency_ms=result["latency_ms"],
            model=result.get("model"),
            comparison=comparison_obj,
        )
    except Exception as e:
        logger.error(f"Error handling chat request: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate answer. Please ensure the model runtime is available and try again.",
        )


@app.post("/api/chat/compare", summary="Compare NQAS Assistant vs Standard ChatGPT")
def compare_endpoint(request: CompareRequest):
    """Generates generic ChatGPT response to compare against NQAS Grounded response."""
    return demobot_agent.get_chatgpt_baseline_answer(request.question)


@app.post("/api/documents/ingest", response_model=IngestResponse, summary="Trigger Document Ingestion")
def ingest_endpoint(request: IngestRequest):
    """Triggers ingestion for the specified or default PDF document."""
    try:
        res = ingest_pdf(pdf_path=request.pdf_path, force=request.force)
        return IngestResponse(**res)
    except PDFExtractionError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PDF extraction error: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion process failed: {str(e)}",
        )


@app.get("/api/documents", summary="List Indexed and Uploaded Documents")
def list_documents():
    """Lists all documents currently indexed in vector store and files in uploads folder."""
    indexed = vector_store.list_documents()
    uploaded_files = []
    if settings.uploads_dir.exists():
        for f in settings.uploads_dir.glob("*.pdf"):
            uploaded_files.append({
                "filename": f.name,
                "size_bytes": f.stat().st_size,
            })
    return {
        "indexed_documents": indexed,
        "total_documents": len(indexed),
        "total_chunks": vector_store.count(),
        "uploaded_files": uploaded_files,
    }


@app.post("/api/documents/upload", summary="Upload and Ingest a new PDF Document")
async def upload_pdf(file: UploadFile = File(...)):
    """Uploads a PDF into the uploads folder and immediately ingests it into DemoBot."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF documents (.pdf) are supported.",
        )

    # Sanitize filename (remove path traversal and illegal chars)
    clean_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", os.path.basename(filename))
    if not clean_name.lower().endswith(".pdf"):
        clean_name += ".pdf"

    target_file_path = settings.uploads_dir / clean_name

    try:
        # Save uploaded file
        with open(target_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {str(e)}",
        )

    # Verify and Ingest
    try:
        ingest_res = ingest_pdf(target_file_path, force=True)
        return {
            "status": "success",
            "message": f"Successfully uploaded and indexed '{clean_name}'.",
            "document": clean_name,
            "page_count": ingest_res["page_count"],
            "chunk_count": ingest_res["chunk_count"],
            "total_chunks": vector_store.count(),
            "total_documents": len(vector_store.list_documents()),
        }
    except PDFExtractionError as e:
        # If extraction fails, remove the invalid file
        if target_file_path.exists():
            target_file_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or unreadable PDF: {str(e)}",
        )
    except Exception as e:
        logger.error(f"Failed to ingest uploaded PDF: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process and embed document: {str(e)}",
        )


@app.post("/api/documents/ingest-folder", summary="Ingest all PDFs in uploads folder")
def ingest_folder_endpoint(force: bool = False):
    """Scans the uploads/ folder and indexes all available PDFs."""
    from ingest import ingest_folder
    try:
        res = ingest_folder(settings.uploads_dir, force=force)
        return res
    except Exception as e:
        logger.error(f"Folder ingestion failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Folder ingestion failed: {str(e)}",
        )


@app.post("/api/chat/reset", summary="Reset Session History")
def reset_session(request: ResetSessionRequest):
    """Clears conversation history for a given session."""
    demobot_agent.reset_session(request.session_id)
    return {"status": "success", "message": f"Session '{request.session_id}' cleared."}



# ---------- Frontend Web Interface ----------
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse, summary="DemoBot Web Interface")
def get_ui():
    """Serves the DemoBot chat UI."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>DemoBot API is running. Missing static/index.html</h1>")


@app.get("/architecture", response_class=HTMLResponse, summary="System Architecture & Flow Visualizer")
def get_architecture():
    """Serves the interactive architecture and AWS scale presentation."""
    arch_file = STATIC_DIR / "system_architecture.html"
    if arch_file.exists():
        with open(arch_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Architecture visualizer file not found.</h1>")
