"""Thin wrappers over Ollama. FAKE_MODELS=1 gives a deterministic offline stand-in for tests."""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

DIM = 256


class LLMUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable, times out, or returns an error."""


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def _model_prefixes() -> tuple[str, str]:
    """Return (document_prefix, query_prefix) appropriate for the active embed model."""
    name = C.EMBED_MODEL.lower()
    if "nomic" in name:
        return C.EMBED_DOC_PREFIX, C.EMBED_QUERY_PREFIX
    if "mxbai" in name:
        return "", "Represent this sentence for searching relevant passages: "
    return os_prefix("EMBED_DOC_PREFIX", ""), os_prefix("EMBED_QUERY_PREFIX", "")


def os_prefix(env_key: str, default: str) -> str:
    import os

    return os.getenv(env_key, default)


def format_doc(text: str) -> str:
    doc_prefix, _ = _model_prefixes()
    return f"{doc_prefix}{text}"


def format_query(text: str) -> str:
    _, query_prefix = _model_prefixes()
    return f"{query_prefix}{text}"


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 matrix (n, d). Normalised => dot product == cosine."""
    if not texts:
        return np.zeros((0, DIM), dtype="float32")

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        try:
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": texts},
                timeout=120,
            )
            r.raise_for_status()
            m = np.array(r.json()["embeddings"], dtype="float32")
        except httpx.ConnectError as e:
            raise LLMUnavailableError(
                f"Ollama is not running at {C.OLLAMA_URL}. "
                "Start the Ollama app or run 'ollama serve' in a terminal, then try again."
            ) from e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise LLMUnavailableError(
                    f"Model '{C.EMBED_MODEL}' not found in Ollama. "
                    f"Run 'ollama pull {C.EMBED_MODEL}' or set EMBED_MODEL to an installed model."
                ) from e
            raise LLMUnavailableError(
                f"Embedding model '{C.EMBED_MODEL}' error at {C.OLLAMA_URL}: {e}"
            ) from e
        except httpx.HTTPError as e:
            raise LLMUnavailableError(
                f"Embedding model '{C.EMBED_MODEL}' unavailable at {C.OLLAMA_URL}: {e}"
            ) from e
        except (KeyError, ValueError) as e:
            raise LLMUnavailableError(
                f"Unexpected embedding response from {C.OLLAMA_URL}: {e}"
            ) from e

    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


def chat(system: str, user: str) -> str:
    """Send a system + user prompt to the chat model and return the response text."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]

    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180,
            json={
                "model": C.CHAT_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except httpx.ConnectError as e:
        raise LLMUnavailableError(
            f"Ollama is not running at {C.OLLAMA_URL}. "
            "Start the Ollama app or run 'ollama serve' in a terminal, then try again."
        ) from e
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise LLMUnavailableError(
                f"Model '{C.CHAT_MODEL}' not found in Ollama. "
                f"Run 'ollama pull {C.CHAT_MODEL}' or set CHAT_MODEL to an installed model."
            ) from e
        raise LLMUnavailableError(
            f"Chat model '{C.CHAT_MODEL}' error at {C.OLLAMA_URL}: {e}"
        ) from e
    except httpx.HTTPError as e:
        raise LLMUnavailableError(
            f"Chat model '{C.CHAT_MODEL}' unavailable at {C.OLLAMA_URL}: {e}"
        ) from e
    except (KeyError, ValueError) as e:
        raise LLMUnavailableError(
            f"Unexpected chat response from {C.OLLAMA_URL}: {e}"
        ) from e
