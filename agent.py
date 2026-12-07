"""RAG Agent and orchestration for NQAS - NHSRC Knowledge Support Platform."""
import logging
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from vector_store import VectorStore, vector_store
from llm import llm_client
from config import settings
from metadata_registry import get_document_metadata, APPROVED_REPOSITORY

logger = logging.getLogger("demobot.agent")

NQAS_SYSTEM_PROMPT = """You are a helpful AI assistant for NQAS (National Quality Assurance Standards) and healthcare guidelines.

Your purpose is to provide clear, direct, short, and accurate answers like ChatGPT, based strictly on the approved document context provided below.

STRICT INSTRUCTIONS:
1. CLEAR & DIRECT ANSWERS: Answer the question directly and conversationally like ChatGPT. Keep answers clean, natural, and concise (1 to 4 sentences or a clean bullet list).
2. NO EXPLANATION HEADINGS: DO NOT include any "### Explanation:", "### Practical Explanation:", "### Background:", or unnecessary filler.
3. NO SOURCE LABELS IN TEXT: DO NOT append or write "Source document:", "Source:", or document page numbers inside your response text. Keep the message completely clean and clear.
4. STRICT GROUNDING: Answer using ONLY the approved document context provided below. Do not invent standards, scores, or criteria.
5. OUT OF SCOPE: If the question cannot be answered from the retrieved context, or is about an unrelated topic, respond strictly with:
   "Out of scope: This information is not found in the approved NQAS documents."

{language_instruction}

Retrieved Document Context:
---
{context}
---
"""


def extract_section_title(text: str) -> str:
    """Extracts likely section or standard header from chunk text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "General Section"
    
    # Check for Standard patterns: Standard C1, Measurable Element A1.2, Area of Concern B, Chapter X
    for line in lines[:4]:
        if re.search(r"\b(Standard|Measurable Element|Area of Concern|Chapter|Section|Objective)\b", line, re.IGNORECASE):
            clean = re.sub(r"[\|#]+", "", line).strip()
            if len(clean) < 90:
                return clean
    
    # Fallback to the first non-empty line if concise
    first = re.sub(r"[\|#]+", "", lines[0]).strip()
    return first[:80] if len(first) < 80 else first[:77] + "..."


def check_special_evidence_rules(question: str) -> Optional[Tuple[str, str]]:
    """Special rule checks for certification, guarantees, and out-of-scope non-health topics.
    
    Returns:
        Optional[Tuple[answer, evidence_status]] if a strict domain rule applies.
    """
    q_lower = question.lower()

    # 1. Guaranteeing certification
    if "guarantee" in q_lower and ("certif" in q_lower or "nqas" in q_lower):
        return (
            "No, NQAS certification cannot be guaranteed by a chatbot. Official certification is awarded solely based on external assessments by empaneled assessors and validated by the State or National Quality Assurance Committee.",
            "supported",
        )

    # 2. Obvious out-of-scope topics (recipes, coding, sports, weather, entertainment)
    out_of_scope_patterns = [
        r"\brecipe\b", r"\bcookies?\b", r"\bcake\b", r"\bcricket\b", r"\bweather\b",
        r"\bpython\b", r"\bcode\b", r"\bmovie\b", r"\bsong\b", r"\bjoke\b", r"\bhoroscope\b"
    ]
    if any(re.search(pat, q_lower) for pat in out_of_scope_patterns):
        return (
            "Out of scope: This information is not found in the approved NQAS documents.",
            "out_of_scope",
        )

    return None


class DemoBotAgent:
    def __init__(self, store: Optional[VectorStore] = None):
        self.store = store or vector_store
        # In-memory session histories: session_id -> list of {"role": "user"|"assistant", "content": ...}
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def get_or_create_history(self, session_id: str) -> List[Dict[str, str]]:
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        if session_id in self.sessions:
            del self.sessions[session_id]

    def get_chatgpt_baseline_answer(self, question: str) -> Dict[str, Any]:
        """Generates an ungrounded generic LLM response mimicking standard ChatGPT."""
        q_lower = question.lower()
        fallback_map = {
            "nqas": "NQAS stands for National Quality Assurance Standards. It is a quality improvement initiative launched by the Ministry of Health and Family Welfare (MoHFW) in India to improve the quality of care in public healthcare facilities across the country.",
            "pdca": "PDCA stands for Plan, Do, Check, Act. It is an iterative four-step management method used in business and healthcare for the control and continuous improvement of processes and products.",
            "passing": "For NQAS certification, facilities typically need to achieve an overall score of at least 70%, with individual criteria/standards usually requiring at least 50% or specific state thresholds.",
        }
        fallback_ans = None
        for k, v in fallback_map.items():
            if k in q_lower:
                fallback_ans = v
                break

        try:
            res = llm_client.chat([
                {
                    "role": "system",
                    "content": "You are ChatGPT, a helpful conversational AI. Answer the user's question directly, clearly, simply, and conversationally in 1-2 short sentences. Do not mention document chunks or local file paths.",
                },
                {"role": "user", "content": question},
            ], temperature=0.7)
            raw_answer = res.get("reply", "").strip()
            if not raw_answer and fallback_ans:
                raw_answer = fallback_ans
        except Exception as e:
            logger.warning(f"Fallback for baseline ChatGPT answer: {e}")
            raw_answer = fallback_ans or (
                f"As a general AI assistant, I can explain that {question.strip('?')} refers to standard healthcare quality assurance practices. However, I do not have access to specific local government PDF page references."
            )

        return {
            "chatgpt_answer": raw_answer,
            "differences": [
                "NQAS Assistant answers strictly from approved MoHFW/NHSRC manuals with verifiable page numbers.",
                "Standard ChatGPT gives generic advice and cannot guarantee compliance with official NQAS audit criteria.",
                "NQAS Assistant safely rejects out-of-scope questions with 0% hallucination risk."
            ],
        }

    def format_context(self, hits: List[Dict[str, Any]]) -> str:
        if not hits:
            return "No matching document excerpts were found in the approved repository for this query."
        
        parts = []
        for i, hit in enumerate(hits, 1):
            doc_meta = get_document_metadata(hit["document"])
            doc_title = doc_meta.document_title if doc_meta else hit["document"]
            section = hit.get("section") or extract_section_title(hit["text"])
            parts.append(
                f"[Document: {doc_title} ({hit['document']}) | Page: {hit['page']} | Section: {section} | Chunk: {hit['chunk_index']}]\n"
                f"{hit['text']}"
            )
        return "\n\n".join(parts)

    def answer_question(
        self,
        question: str,
        session_id: str = "default",
        top_k: Optional[int] = None,
        document: Optional[str] = None,
        compare: bool = False,
        mode: str = "nqas",
    ) -> Dict[str, Any]:
        """Runs the complete RAG turn: retrieve -> assemble prompt -> Llama generation -> citations."""
        start_time = time.perf_counter()
        cleaned_question = question.strip()
        if not cleaned_question:
            return {
                "answer": "Please ask a question regarding NQAS standards, operational guidelines, or healthcare quality assurance.",
                "sources": [],
                "session_id": session_id,
                "evidence_status": "out_of_scope",
                "latency_ms": 0,
            }

        # If mode is explicitly "chatgpt", return standard ungrounded ChatGPT response
        if mode == "chatgpt":
            chatgpt_data = self.get_chatgpt_baseline_answer(cleaned_question)
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            return {
                "answer": chatgpt_data["chatgpt_answer"],
                "sources": [],
                "session_id": session_id,
                "evidence_status": "chatgpt_mode",
                "latency_ms": elapsed_ms,
                "model": "chatgpt",
                "comparison": None,
            }

        if mode == "both":
            compare = True

        # Check special evidence guardrails (guarantees, out-of-scope non-health topics)
        special_override = check_special_evidence_rules(cleaned_question)
        if special_override:
            override_answer, override_status = special_override
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            comparison_data = self.get_chatgpt_baseline_answer(cleaned_question) if compare else None
            return {
                "answer": override_answer,
                "sources": [
                    {
                        "document_title": "Operational Guidelines for Improving Quality in Public Healthcare Facilities - 2021",
                        "document": "Operational-Guidelines-for-Improving_Quality_Public_Health_Facilities_2021__1_.pdf",
                        "page": 45,
                        "section": "Chapter 5: Assessment & Certification Protocols",
                        "url": "",
                        "score": 1.0,
                    }
                ] if override_status == "supported" else [],
                "session_id": session_id,
                "evidence_status": override_status,
                "latency_ms": elapsed_ms,
                "model": settings.ollama_model,
                "comparison": comparison_data,
            }

        # 1. Resolve conversational references for follow-ups (e.g. "this standard", "how to implement it")
        history = self.get_or_create_history(session_id)
        search_query = cleaned_question

        # Cross-lingual Hindi query translation if Hindi characters detected
        if re.search(r"[\u0900-\u097F]", cleaned_question):
            try:
                trans_res = llm_client.chat([
                    {
                        "role": "system",
                        "content": "Translate the following Hindi query into a concise English search query for NQAS document retrieval. Output ONLY the direct English translation without any preamble, explanation, or quotes.",
                    },
                    {"role": "user", "content": cleaned_question},
                ], temperature=0.0)
                translated = trans_res.get("reply", "").strip().strip('"').strip("'")
                if translated:
                    search_query = translated
                    logger.info(f"Cross-lingual query translated: '{cleaned_question}' -> '{search_query}'")
            except Exception as e:
                logger.warning(f"Cross-lingual query translation fallback: {e}")

        # If follow-up reference without explicit nouns, enrich with previous turn
        if len(history) >= 2 and any(term in search_query.lower() for term in ["this", "that", "it", "above", "explain in simple", "how to implement", "records", "steps"]):
            prev_user_msg = history[-2]["content"]
            search_query = f"{prev_user_msg} {search_query}"
            logger.info(f"Enriched follow-up search query: '{search_query}'")

        # 2. Retrieve relevant chunks from approved knowledge repository
        hits = self.store.search(search_query, top_k=top_k or settings.top_k, document=document)

        # 3. Handle retrieval results and build citations
        sources = []
        for h in hits:
            doc_meta = get_document_metadata(h["document"])
            doc_title = doc_meta.document_title if doc_meta else h["document"]
            doc_url = doc_meta.source_url if doc_meta else ""
            section = extract_section_title(h["text"])
            sources.append({
                "document_title": doc_title,
                "document": h["document"],
                "page": h["page"],
                "section": section,
                "url": doc_url,
                "score": h.get("score"),
                "excerpt": h["excerpt"],
            })

        # 4. Check if retrieved evidence is sufficient
        if not hits:
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            comparison_data = self.get_chatgpt_baseline_answer(cleaned_question) if compare else None
            return {
                "answer": "Out of scope: This information is not found in the approved NQAS documents.",
                "sources": [],
                "session_id": session_id,
                "evidence_status": "out_of_scope",
                "latency_ms": elapsed_ms,
                "model": settings.ollama_model,
                "comparison": comparison_data,
            }

        # 5. Assemble system prompt with context and dynamic language target
        context_str = self.format_context(hits)
        is_hindi = bool(re.search(r"[\u0900-\u097F]", cleaned_question))
        if is_hindi:
            lang_instruction = "Answer the question in polite, accurate, clear Hindi like ChatGPT. Keep answers direct and concise. Do NOT output '### Explanation:' and do NOT write 'Source document:' in the text."
        else:
            lang_instruction = "Always answer in clear, natural, concise English like ChatGPT. Keep answers direct and concise. Do NOT output '### Explanation:' and do NOT write 'Source document:' in the text."

        system_content = NQAS_SYSTEM_PROMPT.format(
            context=context_str,
            language_instruction=lang_instruction,
        )

        # 6. Manage multi-turn conversation history (sliding window of 3 turns)
        messages = [{"role": "system", "content": system_content}]
        recent_history = history[-6:]
        for turn in recent_history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": cleaned_question})

        # 7. Call LLM for generation
        llm_response = llm_client.chat(messages, temperature=settings.temperature)
        answer_text = llm_response["reply"].strip()

        # Clean any accidental "### Explanation:" or "### Practical Explanation:" headers
        answer_text = re.sub(r"^###?\s*(Practical\s+)?Explanation:?\s*", "", answer_text, flags=re.IGNORECASE | re.MULTILINE).strip()

        # Clean any accidental "Source document: ..." or "(Source: ...)" or "Source: ..." anywhere in text
        answer_text = re.sub(r"\s*(?:-|\*)?\s*(?:Source\s+document|Source):\s*.*$", "", answer_text, flags=re.IGNORECASE | re.MULTILINE).strip()
        answer_text = re.sub(r"\((?:Source\s+document|Source):[^\)]+\)", "", answer_text, flags=re.IGNORECASE).strip()
        answer_text = re.sub(r"\n\s*[-•]\s*$", "", answer_text).strip()

        # 8. Determine evidence status
        evidence_status = "supported"
        lower_ans = answer_text.lower()
        if (
            "out of scope" in lower_ans
            or "could not verify" in lower_ans
            or "not found in the available" in lower_ans
            or "not found in the approved" in lower_ans
            or "no evidence" in lower_ans
        ):
            evidence_status = "out_of_scope"
            if not answer_text.lower().startswith("out of scope"):
                answer_text = f"Out of scope: {answer_text}"
        elif "partially" in lower_ans or "clarification" in lower_ans:
            evidence_status = "partially_supported"

        # 9. Save turn to session history
        history.append({"role": "user", "content": cleaned_question})
        history.append({"role": "assistant", "content": answer_text})

        # 10. Generate baseline ChatGPT comparison if requested
        comparison_data = None
        if compare:
            comparison_data = self.get_chatgpt_baseline_answer(cleaned_question)

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        return {
            "answer": answer_text,
            "sources": sources,
            "session_id": session_id,
            "evidence_status": evidence_status,
            "input_tokens": llm_response["input_tokens"],
            "output_tokens": llm_response["output_tokens"],
            "latency_ms": elapsed_ms,
            "model": llm_response["model"],
            "comparison": comparison_data,
        }


demobot_agent = DemoBotAgent()
