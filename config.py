"""Configuration settings for DemoBot."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    def __init__(self):
        self.llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
        self.ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
        
        uploads_dir_name = os.getenv("UPLOADS_DIR", "uploads")
        self.uploads_dir: Path = (BASE_DIR / uploads_dir_name) if not os.path.isabs(uploads_dir_name) else Path(uploads_dir_name)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        pdf_name = os.getenv("PDF_PATH", "REV__3_JUNE_1591_NQASA_Guidebook_for_HWC__Sub-centre__03-11-2022__1_.pdf")
        candidate = (BASE_DIR / pdf_name) if not os.path.isabs(pdf_name) else Path(pdf_name)
        if not candidate.exists() and (self.uploads_dir / pdf_name).exists():
            candidate = self.uploads_dir / pdf_name
        if not candidate.exists() and (self.uploads_dir / os.path.basename(pdf_name)).exists():
            candidate = self.uploads_dir / os.path.basename(pdf_name)
        if not candidate.exists():
            found_pdfs = list(self.uploads_dir.glob("*.pdf"))
            if found_pdfs:
                candidate = found_pdfs[0]
        self.pdf_path: Path = candidate
        
        storage_name = os.getenv("INDEX_STORAGE_PATH", "index.json")
        self.index_storage_path: Path = (BASE_DIR / storage_name) if not os.path.isabs(storage_name) else Path(storage_name)

        self.app_host: str = os.getenv("APP_HOST", "0.0.0.0")

        self.app_port: int = int(os.getenv("APP_PORT", "8000"))
        self.similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
        self.top_k: int = int(os.getenv("TOP_K", "4"))
        self.temperature: float = float(os.getenv("TEMPERATURE", "0.0"))
        self.request_timeout: float = float(os.getenv("REQUEST_TIMEOUT", "60.0"))


settings = Settings()
