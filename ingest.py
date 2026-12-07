"""PDF Ingestion pipeline runner for DemoBot."""
import argparse
import sys
from pathlib import Path
from typing import Optional
from config import settings
from extractor import extract_pdf_pages, PDFExtractionError
from chunker import chunk_pages
from vector_store import vector_store


def ingest_pdf(pdf_path: Optional[Path | str] = None, force: bool = False) -> dict:
    """Ingests a PDF file into the vector store.
    
    Returns:
        dict with document name, page count, chunk count, and index status.
    """
    target_path = Path(pdf_path) if pdf_path else settings.pdf_path
    
    if not target_path.exists():
        raise PDFExtractionError(f"PDF not found at {target_path}")

    doc_name = target_path.name
    print(f"[ingest] Starting ingestion for: {doc_name}")

    # Step 1: Extraction
    pages = extract_pdf_pages(target_path)
    print(f"[ingest] Extracted {len(pages)} pages.")

    # Step 2: Chunking
    chunks = chunk_pages(pages, document_name=doc_name)
    print(f"[ingest] Generated {len(chunks)} chunks with overlapping context.")

    # Step 3: Embed & Store
    chunk_count = vector_store.build_index(chunks, force_reindex=force)
    print(f"[ingest] Ingestion completed. Vector store contains {chunk_count} chunks.")

    return {
        "status": "success",
        "document": doc_name,
        "page_count": len(pages),
        "chunk_count": chunk_count,
        "storage_path": str(vector_store.storage_path),
    }


def ingest_folder(folder_path: Optional[Path | str] = None, force: bool = False) -> dict:
    """Ingests all PDF files found in the specified or default uploads folder."""
    target_dir = Path(folder_path) if folder_path else settings.uploads_dir
    if not target_dir.exists():
        raise PDFExtractionError(f"Uploads folder not found at {target_dir}")

    pdf_files = sorted(list(target_dir.glob("*.pdf")) + list(target_dir.glob("*.PDF")))
    if not pdf_files:
        print(f"[ingest] No PDF documents found in folder: {target_dir}")
        return {
            "status": "empty",
            "folder": str(target_dir),
            "ingested_files": [],
            "total_chunks": vector_store.count(),
        }

    print(f"[ingest] Found {len(pdf_files)} PDF(s) in {target_dir.name}/ to ingest...")
    results = []
    for pdf_file in pdf_files:
        try:
            res = ingest_pdf(pdf_file, force=force)
            results.append(res)
        except Exception as e:
            print(f"[ingest] Error ingesting {pdf_file.name}: {e}")

    return {
        "status": "success",
        "folder": str(target_dir),
        "documents_count": len(results),
        "ingested_files": [r["document"] for r in results],
        "total_chunks": vector_store.count(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF documents into DemoBot Vector Store")
    parser.add_argument("--pdf", type=str, default=None, help="Path to single PDF file")
    parser.add_argument("--folder", type=str, default=None, help="Path to folder containing PDF files")
    parser.add_argument("--force", action="store_true", help="Force re-indexing even if index exists")
    args = parser.parse_args()

    try:
        if args.folder or (not args.pdf and settings.uploads_dir.exists()):
            res = ingest_folder(args.folder, force=args.force)
            print(f"[ingest] Folder Ingestion Success: {res}")
        else:
            res = ingest_pdf(args.pdf, force=args.force)
            print(f"[ingest] Success: {res}")
    except PDFExtractionError as e:
        print(f"[ingest] PDF Extraction Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ingest] Ingestion Error: {e}", file=sys.stderr)
        sys.exit(1)

