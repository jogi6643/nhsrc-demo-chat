"""Chunking module for document segmentation with metadata."""
from dataclasses import dataclass, asdict
from typing import List
from extractor import ExtractedPage


@dataclass
class DocumentChunk:
    id: str
    document: str
    page: int
    chunk_index: int
    text: str
    excerpt: str

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_pages(
    pages: List[ExtractedPage],
    document_name: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[DocumentChunk]:
    """Splits extracted PDF pages into contextual overlapping chunks with page metadata."""
    chunks: List[DocumentChunk] = []
    chunk_counter = 0

    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue

        # If the page content is already compact (like under chunk_size * 1.2), keep it as a single chunk
        # to avoid splitting cohesive forms/tables unnecessarily.
        if len(page_text) <= chunk_size * 1.3:
            chunk_counter += 1
            chunks.append(
                DocumentChunk(
                    id=f"{document_name}#p{page.page_number}#c{chunk_counter}",
                    document=document_name,
                    page=page.page_number,
                    chunk_index=chunk_counter,
                    text=page_text,
                    excerpt=page_text[:180] + ("..." if len(page_text) > 180 else ""),
                )
            )
            continue

        # Split into paragraphs or line groups first to avoid breaking lines mid-sentence
        paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
        current_chunk_lines: List[str] = []
        current_length = 0

        # Break lines down
        lines = []
        for para in paragraphs:
            for line in para.split("\n"):
                if line.strip():
                    lines.append(line.strip())

        i = 0
        while i < len(lines):
            line = lines[i]
            current_chunk_lines.append(line)
            current_length += len(line) + 1

            if current_length >= chunk_size or i == len(lines) - 1:
                chunk_text = "\n".join(current_chunk_lines).strip()
                if chunk_text:
                    chunk_counter += 1
                    chunks.append(
                        DocumentChunk(
                            id=f"{document_name}#p{page.page_number}#c{chunk_counter}",
                            document=document_name,
                            page=page.page_number,
                            chunk_index=chunk_counter,
                            text=chunk_text,
                            excerpt=chunk_text[:180] + ("..." if len(chunk_text) > 180 else ""),
                        )
                    )

                # Overlap: keep the last few lines that sum up to ~chunk_overlap
                overlap_lines: List[str] = []
                overlap_len = 0
                for rev_line in reversed(current_chunk_lines):
                    if overlap_len + len(rev_line) <= chunk_overlap:
                        overlap_lines.insert(0, rev_line)
                        overlap_len += len(rev_line) + 1
                    else:
                        break

                current_chunk_lines = overlap_lines
                current_length = overlap_len

            i += 1

    return chunks
