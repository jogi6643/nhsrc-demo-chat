"""Vector store for chunk indexing, persistence, and semantic retrieval."""
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from chunker import DocumentChunk
from llm import cosine_similarity, llm_client
from config import settings

logger = logging.getLogger("demobot.vector_store")


class VectorStore:
    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = storage_path or settings.index_storage_path
        self.chunks: List[Dict[str, Any]] = []
        if self.storage_path.exists():
            self.load()


    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    def count(self) -> int:
        return len(self.chunks)

    def save(self) -> None:
        """Persists the in-memory chunks and embeddings to JSON file."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2)
        logger.info(f"Saved {len(self.chunks)} chunks to {self.storage_path}")

    def load(self) -> bool:
        """Loads index from storage path if it exists."""
        if not self.storage_path.exists():
            return False
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            logger.info(f"Loaded {len(self.chunks)} chunks from {self.storage_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load vector store from {self.storage_path}: {e}")
            self.chunks = []
            return False

    def list_documents(self) -> List[Dict[str, Any]]:
        """Returns summary of all unique documents currently indexed."""
        docs: Dict[str, Dict[str, Any]] = {}
        for c in self.chunks:
            doc_name = c.get("document", "unknown")
            if doc_name not in docs:
                docs[doc_name] = {"document": doc_name, "chunk_count": 0, "pages": set()}
            docs[doc_name]["chunk_count"] += 1
            docs[doc_name]["pages"].add(c.get("page", 1))
        
        return [
            {
                "document": name,
                "chunk_count": info["chunk_count"],
                "pages": sorted(list(info["pages"])),
                "page_count": len(info["pages"]),
            }
            for name, info in docs.items()
        ]

    def upsert_document_chunks(self, doc_name: str, doc_chunks: List[DocumentChunk]) -> int:
        """Adds or updates chunks for a specific document without wiping other documents."""
        # 1. Filter out existing chunks for this specific document
        retained_chunks = [c for c in self.chunks if c.get("document") != doc_name]
        logger.info(f"Retained {len(retained_chunks)} chunks from other documents.")

        # 2. Embed new chunks
        logger.info(f"Generating embeddings for {len(doc_chunks)} chunks of '{doc_name}'...")
        new_indexed = []
        for chunk in doc_chunks:
            embedding = llm_client.embed_text(chunk.text)
            new_indexed.append({
                "id": chunk.id,
                "document": chunk.document,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "excerpt": chunk.excerpt,
                "embedding": embedding,
            })

        # 3. Combine and save
        self.chunks = retained_chunks + new_indexed
        self.save()
        logger.info(f"Updated index. Total chunks across all documents: {len(self.chunks)}")
        return len(new_indexed)

    def build_index(self, doc_chunks: List[DocumentChunk], force_reindex: bool = False) -> int:
        """Embeds and indexes all document chunks."""
        if not doc_chunks:
            return 0
        doc_name = doc_chunks[0].document
        return self.upsert_document_chunks(doc_name, doc_chunks)


    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        document: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Finds the most relevant chunks using Hybrid Search (Dense Embedding + Lexical Matching + Exact Phrase Boost).
        
        Also filters by document if specified, and applies dynamic noise cutoff to drop irrelevant distractor chunks.
        """
        import re
        if not self.chunks:
            return []

        k = top_k if top_k is not None else settings.top_k
        threshold = min_score if min_score is not None else settings.similarity_threshold

        # Filter chunks if a specific document is targeted
        pool = self.chunks
        if document and document.lower() not in ("all", "", "none"):
            pool = [c for c in self.chunks if c.get("document") == document]
            if not pool:
                pool = [c for c in self.chunks if document.lower() in c.get("document", "").lower()]
            if not pool:
                pool = self.chunks

        query_embedding = llm_client.embed_text(query)

        # Preprocess query for lexical and phrase matching
        stopwords = {
            "kya", "hai", "ye", "yeh", "batao", "what", "is", "the", "in", "and",
            "or", "of", "to", "for", "a", "an", "on", "at", "about", "me"
        }
        words = [w.lower() for w in re.findall(r"\w+", query) if w.lower() not in stopwords]
        query_clean = re.sub(
            r"[?.,!:\'\"\`]|kya hai|batao|ye kya hai|please", "", query, flags=re.IGNORECASE
        ).strip().lower()

        scored_chunks = []
        for item in pool:
            dense_score = cosine_similarity(query_embedding, item["embedding"])
            
            item_text_lower = item["text"].lower()
            item_words = set(re.findall(r"\w+", item_text_lower))

            # Lexical keyword overlap
            overlap = (
                len(set(words).intersection(item_words)) / max(len(words), 1)
                if words else 0.0
            )

            # Exact phrase match boost
            phrase_boost = 0.35 if (len(query_clean) > 8 and query_clean in item_text_lower) else 0.0

            # Combined hybrid score (Dense 55% + Lexical 45% + Exact Match Boost)
            hybrid_score = (dense_score * 0.55) + (overlap * 0.45) + phrase_boost

            scored_chunks.append({
                "id": item["id"],
                "document": item["document"],
                "page": item["page"],
                "chunk_index": item["chunk_index"],
                "text": item["text"],
                "excerpt": item["excerpt"],
                "score": round(hybrid_score, 4),
                "dense_score": round(dense_score, 4),
            })

        # Sort descending by hybrid score
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)

        if not scored_chunks:
            return []

        # Filter strictly by similarity threshold
        relevant = [c for c in scored_chunks if c["score"] >= threshold]
        if not relevant:
            return []

        # Dynamic Noise Cutoff: If top result is strong, drop chunks that are more than 0.22 behind the leader
        top_score = relevant[0]["score"]
        dynamic_cutoff = max(threshold, top_score - 0.22)
        relevant = [c for c in relevant if c["score"] >= dynamic_cutoff]

        return relevant[:k]




vector_store = VectorStore()
