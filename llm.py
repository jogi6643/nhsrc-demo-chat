"""LLM and Embedding service integration for Llama via Ollama / OpenAI-compatible API."""
import json
import math
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Tuple
from openai import OpenAI
from config import settings


class LLMError(Exception):
    """Raised when communication with LLM or Embedding service fails."""
    pass


class LLMClient:
    def __init__(self):
        self.base_url = settings.ollama_base_url
        self.model = settings.ollama_model
        self.embed_model = settings.embedding_model
        self.timeout = settings.request_timeout
        self.openai_client = OpenAI(
            base_url=f"{self.base_url}/v1",
            api_key="ollama",
            timeout=self.timeout,
        )

    def is_available(self) -> Tuple[bool, str]:
        """Checks if the Ollama service is reachable and has the required models."""
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/tags",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode())
                model_names = [m.get("name", "") for m in data.get("models", [])]
                
                # Check model availability (exact or tag prefix match)
                chat_found = any(self.model in name for name in model_names)
                embed_found = any(self.embed_model in name for name in model_names)
                
                if not chat_found:
                    return False, f"LLM model '{self.model}' not found in Ollama models: {model_names}"
                if not embed_found:
                    return False, f"Embedding model '{self.embed_model}' not found in Ollama models: {model_names}"
                
                return True, f"Ollama is running with '{self.model}' and '{self.embed_model}'."
        except urllib.error.URLError as e:
            return False, f"Could not connect to Ollama at {self.base_url}: {e.reason}"
        except Exception as e:
            return False, f"Health check failed: {str(e)}"

    def embed_text(self, text: str) -> List[float]:
        """Generates embedding vector for a piece of text using the embedding model."""
        payload = json.dumps({"model": self.embed_model, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
                embedding = data.get("embedding")
                if not embedding or not isinstance(embedding, list):
                    raise LLMError(f"Invalid embedding response from {self.embed_model}")
                return embedding
        except urllib.error.URLError as e:
            raise LLMError(f"Embedding service connection error at {self.base_url}: {e.reason}") from e
        except Exception as e:
            raise LLMError(f"Failed to generate embedding: {str(e)}") from e

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> Dict[str, Any]:
        """Sends chat messages to Llama model and returns response with metrics."""
        start_time = time.perf_counter()
        try:
            response = self.openai_client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            reply = response.choices[0].message.content or ""
            usage = response.usage

            return {
                "reply": reply,
                "input_tokens": usage.prompt_tokens if usage else 0,
                "output_tokens": usage.completion_tokens if usage else 0,
                "latency_ms": elapsed_ms,
                "model": self.model,
            }
        except Exception as e:
            raise LLMError(f"Llama chat completion error: {str(e)}") from e


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Computes cosine similarity between two numerical vectors."""
    dot = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


llm_client = LLMClient()
