"""PDF Processing and Data Extraction pipeline for DemoBot."""
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(Exception):
    """Raised when PDF extraction fails due to invalid, empty, or corrupted files."""
    pass


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    char_count: int
    is_scanned: bool = False


def clean_text(raw_text: str) -> str:
    """Cleans extracted text without losing structural information (tables, lists, bullets)."""
    if not raw_text:
        return ""
    
    # Replace non-breaking spaces and zero-width spaces
    text = raw_text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    
    # Normalize multiple spaces on the same line while keeping indentation/linebreaks
    lines = []
    for line in text.splitlines():
        # Collapse excessive interior spaces (more than 2 spaces to 2 spaces for alignment)
        cleaned_line = re.sub(r"[ \t]{3,}", "  ", line).strip()
        if cleaned_line:
            lines.append(cleaned_line)
    
    return "\n".join(lines)


def is_ocr_available() -> bool:
    """Checks if tesseract OCR command is available on the host system."""
    return shutil.which("tesseract") is not None


def run_ocr_fallback(pdf_path: Path, page_num: int) -> Optional[str]:
    """Runs OCR fallback if tesseract is installed."""
    if not is_ocr_available():
        return None
    try:
        # If tesseract is installed on the machine, we could invoke it
        res = subprocess.run(
            ["tesseract", str(pdf_path), "stdout", "-l", "eng"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 0 and res.stdout.strip():
            return clean_text(res.stdout)
    except Exception:
        pass
    return None


def extract_pdf_pages(file_path: Path | str) -> List[ExtractedPage]:
    """Extracts text from PDF page-by-page preserving document structure and page metadata.
    
    Raises:
        PDFExtractionError: if file is missing, empty, corrupt, or unsupported.
    """
    path = Path(file_path)
    
    if not path.exists():
        raise PDFExtractionError(f"PDF document not found at: {path}")
    
    if not path.is_file():
        raise PDFExtractionError(f"Provided path is not a file: {path}")
        
    file_size = path.stat().st_size
    if file_size == 0:
        raise PDFExtractionError(f"PDF document is empty (0 bytes): {path.name}")
    
    with open(path, "rb") as f:
        header = f.read(5)
        if header != b"%PDF-":
            raise PDFExtractionError(
                f"File '{path.name}' is not a valid PDF document (missing %PDF- header)."
            )
    
    try:
        reader = PdfReader(str(path))
    except (PdfReadError, Exception) as e:
        raise PDFExtractionError(f"Failed to parse PDF document '{path.name}': {str(e)}") from e
    
    if len(reader.pages) == 0:
        raise PDFExtractionError(f"PDF document '{path.name}' contains no pages.")
    
    extracted_pages: List[ExtractedPage] = []
    scanned_count = 0
    
    for idx, page in enumerate(reader.pages):
        page_num = idx + 1
        try:
            raw_text = page.extract_text() or ""
        except Exception as e:
            raw_text = ""
        
        cleaned = clean_text(raw_text)
        is_scanned = len(cleaned.strip()) < 30
        
        if is_scanned:
            scanned_count += 1
            # Attempt OCR fallback if available
            ocr_text = run_ocr_fallback(path, page_num)
            if ocr_text:
                cleaned = ocr_text
                is_scanned = False
        
        extracted_pages.append(
            ExtractedPage(
                page_number=page_num,
                text=cleaned,
                char_count=len(cleaned),
                is_scanned=is_scanned,
            )
        )
    
    # If all pages are completely empty or unextractable scanned pages
    total_chars = sum(p.char_count for p in extracted_pages)
    if total_chars == 0:
        if not is_ocr_available():
            raise PDFExtractionError(
                f"PDF document '{path.name}' appears to be a scanned image with no selectable text, "
                "and OCR (tesseract) is not installed on this system."
            )
        raise PDFExtractionError(
            f"PDF document '{path.name}' contains no readable text even after OCR processing."
        )
    
    return extracted_pages
