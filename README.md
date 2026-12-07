# NHSRC Demo Chat — NQAS Document-Grounded AI Assistant

**NHSRC Demo Chat** is a local, privacy-first **RAG (Retrieval-Augmented Generation)** chatbot built for **NQAS (National Quality Assurance Standards)** and NHSRC healthcare guidelines. Powered by **FastAPI**, **Ollama (`qwen2.5:7b` / `llama3.2:3b`)**, and **Nomic Embed Text**, it delivers a clean, **ChatGPT-like user experience** while staying 100% grounded in approved official PDF documents.

> ### About This Chat (Key Highlights)
> - **ChatGPT-Style Clean Experience:** Simple white-background conversational UI that gives short, direct, easy-to-read answers without cluttered headings or bulky source blocks.
> - **Strictly Document-Grounded (Zero Hallucination):** Answers are generated *only* from the indexed NHSRC/NQAS PDF manuals. It never fabricates standards, scores, or criteria.
> - **Strict Out-of-Scope Protection:** Any question outside the approved healthcare documents (such as general trivia, coding, or unrelated topics) is strictly rejected with: *"Out of scope: This information is not found in the approved NQAS documents."*
> - **Hybrid Search Engine:** Combines dense vector similarity (`nomic-embed-text`) with lexical keyword overlap and exact-phrase boosting for accurate retrieval across large policy manuals.
> - **English & Hindi Support:** Supports questions in both English and Hindi (including cross-lingual search translation) and responds naturally in the user's language.
> - **Live PDF Upload & Auto-Indexing:** Upload new guidelines or policy PDFs anytime via the UI or `/api/documents/upload`, and the assistant immediately embeds and answers from them.
> - **100% Local & Private:** Runs completely offline/locally using Ollama—no external cloud LLM APIs or data sharing required.

---

## 1. Architecture Overview

DemoBot adopts a layered, modular architecture:

```
[ PDF Document ]
       │
       ▼
[ extractor.py ] (pypdf text & table extraction, clean structure, page metadata)
       │
       ▼
[ chunker.py ]   (sliding-window overlapping chunks with document & page IDs)
       │
       ▼
[ vector_store.py ] (JSON/in-memory cosine similarity vector index)
       │
       ▼
[ agent.py ]     (RAG orchestration, system prompt grounding, session memory)
       │
       ▼
[ main.py ]      (FastAPI REST endpoints: /api/chat, /api/health, /api/documents/ingest)
       │
       ▼
[ static/index.html ] (Responsive modern chat UI with citations, loading indicators, reset)
```

---

## 2. Prerequisites & Environment

### Ollama Runtime

Ensure Ollama is running locally with the required models:

```bash
ollama serve
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### Environment Variables (`.env`)

<!-- //llama3.2:3b -->

Create or edit `.env` in the `demobot` root directory:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
EMBEDDING_MODEL=nomic-embed-text
PDF_PATH=Application_for_External_Certification_for_Quality_of_Services.pdf
INDEX_STORAGE_PATH=index.json
APP_HOST=0.0.0.0
APP_PORT=8001
SIMILARITY_THRESHOLD=0.35
TOP_K=4
TEMPERATURE=0.0
```

#### Key Configuration Parameters Explained

| Parameter                  | Default | Purpose                        | Behavior & Tuning                                                                                                                                                                                                                       |
| :------------------------- | :-----: | :----------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`SIMILARITY_THRESHOLD`** | `0.35`  | **Quality / Relevance Filter** | Minimum cosine/hybrid score required for a chunk to be considered relevant. Chunks scoring below this are discarded as noise. Increase (e.g. `0.45`) for stricter retrieval; decrease (e.g. `0.25`) to allow looser matches.            |
| **`TOP_K`**                |   `4`   | **Context Window Budget**      | The maximum number of most relevant chunks passed to the Llama model. Prevents context bloat and reduces token latency while supplying sufficient grounded evidence.                                                                    |
| **`TEMPERATURE`**          |  `0.0`  | **Hallucination Control**      | Controls LLM creativity (range `0.0` - `1.0`). In factual document Q&A, `0.0` ensures strictly deterministic, grounded responses with zero hallucination. Higher values (>0.5) introduce creative variability and risk making up facts. |

---

### Model Comparison: Llama 3.2 (3B) vs. Qwen 2.5 (7B)

DemoBot supports both `llama3.2:3b` and `qwen2.5:7b` via Ollama. You can switch between them anytime simply by setting `OLLAMA_MODEL` in `.env`.

| # | Dimension | Llama 3.2 (3B) | Qwen 2.5 (7B) |
|---|---|---|---|
| **1** | **Model Size & RAM / Footprint** | ~3.2 Billion params (~2.0 GB download). Runs smoothly on 8GB RAM machines and pure CPU. | ~7.6 Billion params (~4.7 GB download). Requires 8GB–16GB+ RAM / Apple Silicon unified memory. |
| **2** | **Reasoning & Table Understanding** | Good for basic factual Q&A and short summaries. Struggles with complex tables, forms, or numerical data. | State-of-the-art reasoning among open-weight 7B models. Exceptional at extracting dense tables, checklists, and structured data. |
| **3** | **Multi-Document Context & Recall** | Has 128k context support, but due to smaller parameter size, may suffer from attention loss over multiple overlapping chunks. | Significantly stronger attention capacity across large context chunks. Accurately pinpoints exact evidence without cross-document confusion. |
| **4** | **Multilingual & Hinglish Capability** | Primarily optimized for English and European languages; weaker on Indian terminology or Hindi/Hinglish queries. | Pre-trained on 18T+ tokens with deep 29+ language support; understands Hindi, Hinglish, and domain-specific vocabulary accurately. |
| **5** | **Speed vs. Output Precision** | Very fast generation (high tokens/sec) and low latency. Ideal for quick chat responses on lower hardware. | Slightly higher generation latency, but provides significantly more detailed, well-structured, and strictly grounded answers. |

#### 5 Key Differences Explained:

1. **Parameters & Hardware Requirements**:
   - **Llama 3.2 (3B)**: Ultra-compact (2.0 GB). It consumes very little memory and is ideal if your system has limited RAM (e.g. 8GB) or if you want lightweight CPU inference without high thermal load.
   - **Qwen 2.5 (7B)**: More than double the parameter count (4.7 GB). It requires more RAM/VRAM, but delivers enterprise-grade text generation.

2. **Complex Document & Table Comprehension**:
   - **Llama 3.2 (3B)**: Suitable for direct paragraph-based answers, but when a PDF has complex tables (e.g. Hospital Data Sheet or Checklist items with tick marks and scores), it can occasionally miss rows or misalign values.
   - **Qwen 2.5 (7B)**: Demonstrates superior understanding of nested tables, checklists, and document hierarchy, extracting multi-column data with high fidelity.

3. **Multi-Document Retrieval & Disambiguation**:
   - **Llama 3.2 (3B)**: When searching across multiple similar PDFs simultaneously, it may occasionally blend contexts if the prompts contain overlapping terms.
   - **Qwen 2.5 (7B)**: Maintains strict separation between documents, accurately following system prompt grounding rules and citing the exact document and page number.

4. **Language & Query Adaptability (Hindi / Hinglish)**:
   - **Llama 3.2 (3B)**: Works best when questions are asked in clean, grammatical English. It may misinterpret colloquial Indian English or Hinglish prompts.
   - **Qwen 2.5 (7B)**: Features extensive multilingual training, seamlessly interpreting queries asked in English, Hindi, or mixed Hinglish.

5. **Speed vs. Precision Trade-off**:
   - **Llama 3.2 (3B)**: Delivers immediate, snappy responses with lowest token latency—ideal for quick demos or real-time autocomplete tasks.
   - **Qwen 2.5 (7B)**: Trades a fraction of speed for comprehensive accuracy, producing clean markdown bullet points, precise quotations, and thorough explanations.

> **Recommendation**: For everyday document Q&A on healthcare applications, forms, and multi-PDF search in DemoBot, **`qwen2.5:7b`** is the recommended choice if you have at least 8GB–16GB RAM. Use **`llama3.2:3b`** if you prioritize fastest response speed and minimal resource usage.

---

## 3. Installation & Setup

1. **Create and activate a virtual environment**:

   ```bash
   cd demobot
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Ingest the PDF**:

   ```bash
   python ingest.py --force
   ```

4. **Run the Application**:

   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8001 --reload
   ```

5. **Open the Chatbot UI**:
   Visit [http://localhost:8001](http://localhost:8001) in your browser.

---

### How to Stop & Restart the Application

#### 1. Stop the Application

- **Graceful Stop (in the terminal where uvicorn is running)**:
  Press `CTRL + C` on your keyboard.
- **Force Stop (if running in background or port 8001 shows "address already in use")**:
  ```bash
  kill -9 $(lsof -ti:8001)
  ```

#### 2. Restart the Application

- After stopping, run the startup command again:
  ```bash
  uvicorn main:app --host 0.0.0.0 --port 8001 --reload
  ```
  _(Note: Because of `--reload`, Uvicorn automatically reloads whenever you edit code files. A manual restart is only needed if the process was stopped)._

#### 3. Stop / Unload Ollama Model

- **Check loaded models in RAM/VRAM**:
  ```bash
  ollama ps
  ```
- **Unload model from memory**:
  ```bash
  ollama stop llama3.2:3b
  ```
- **Stop Ollama completely**:
  ```bash
  pkill -f ollama
  ```

---

## 4. API Endpoints

### `POST /api/chat`

Ask a question grounded in the PDF document.

- **Request**:

  ```bash
  curl -X POST http://127.0.0.1:8001/api/chat \
    -H "Content-Type: application/json" \
    -d '{
      "question": "Who is this application addressed to, and what is their address?",
      "session_id": "session_123"
    }'
  ```

- **Response**:
  ```json
  {
    "answer": "According to the document, the application is addressed to the Joint Secretary (Policy), Ministry of Health & Family Welfare, Government of India, located at Nirman Bhawan, Maulana Azad Road, New Delhi – 110011.",
    "sources": [
      {
        "document": "Application_for_External_Certification_for_Quality_of_Services.pdf",
        "page": 1,
        "excerpt": "To, Joint Secretary (Policy) Ministry of Health & Family Welfare...",
        "score": 0.65
      }
    ],
    "session_id": "session_123",
    "latency_ms": 3200,
    "model": "llama3.2:3b"
  }
  ```

### `GET /api/health`

Check API, vector store, and LLM provider health.

- **Response**:
  ```json
  {
    "status": "healthy",
    "llm_provider": "ollama",
    "model": "llama3.2:3b",
    "embedding_model": "nomic-embed-text",
    "model_status": "Ollama is running with 'llama3.2:3b' and 'nomic-embed-text'.",
    "indexed_chunks": 6,
    "pdf_document": "Application_for_External_Certification_for_Quality_of_Services.pdf",
    "pdf_exists": true
  }
  ```

### `POST /api/documents/upload`

Upload a new PDF document into the `uploads/` folder and automatically embed/index it into DemoBot.

- **Request**: `multipart/form-data` with `file=@path/to/document.pdf`
- **Response**:
  ```json
  {
    "status": "success",
    "message": "Successfully uploaded and indexed 'document.pdf'.",
    "document": "document.pdf",
    "page_count": 3,
    "chunk_count": 7,
    "total_chunks": 13,
    "total_documents": 2
  }
  ```

### `GET /api/documents`

List all indexed documents, page/chunk counts, and files in the `uploads/` directory.

### `POST /api/documents/ingest-folder`

Scan and re-index all PDFs located in the `uploads/` directory.

### `POST /api/chat/reset`

Reset conversation history for an active session.

- **Request**:
  ```json
  {
    "session_id": "session_123"
  }
  ```

---

## 5. Running Tests

Run the test suite with `pytest`:

```bash
pytest tests/test_demobot.py -v
```

All 12 test cases verify PDF extraction, chunking metadata, vector search, grounded answers, out-of-domain refusals, and FastAPI endpoints.
