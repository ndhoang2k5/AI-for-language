from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field


FALLBACK_ANSWER = "Tôi không có đủ dữ liệu để trả lời"
EMBED_DIM = 768
TOKEN_RE = re.compile(r"\w+", re.UNICODE)

app = FastAPI(title="Minimal RAG API")


class EmbedDocumentsRequest(BaseModel):
    documents: list[dict[str, Any]] = Field(default_factory=list)
    max_tokens: int = 256
    overlap: int = 32
    batch_size: int = 16


class EmbedQueryRequest(BaseModel):
    query: str
    max_tokens: int = 256


class GenerateRequest(BaseModel):
    question: str
    context: str
    max_new_tokens: int = 256
    temperature: float = 0.0


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def chunk_words(words: list[str], max_tokens: int, overlap: int) -> list[str]:
    if not words:
        return []
    if max_tokens <= 0:
        max_tokens = 256
    if overlap < 0:
        overlap = 0
    step = max(max_tokens - overlap, 1)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = words[start : start + max_tokens]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + max_tokens >= len(words):
            break
    return chunks


def embed_text(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def best_context_line(question: str, context: str) -> str:
    if not context.strip():
        return FALLBACK_ANSWER

    q_tokens = set(tokenize(question))
    best_line = ""
    best_score = -1.0

    for raw_line in context.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line_tokens = set(tokenize(line))
        if not line_tokens:
            continue

        overlap = len(q_tokens & line_tokens)
        score = overlap / max(len(q_tokens), 1)
        if score > best_score:
            best_score = score
            best_line = line

    return best_line or FALLBACK_ANSWER


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/embed_documents")
def embed_documents(req: EmbedDocumentsRequest) -> dict[str, Any]:
    passages: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []

    for doc_idx, doc in enumerate(req.documents):
        text = str(doc.get("text", "")).strip()
        if not text:
            continue

        words = tokenize(text)
        chunks = chunk_words(words, max_tokens=req.max_tokens, overlap=req.overlap)
        for chunk_idx, chunk in enumerate(chunks):
            passages.append(
                {
                    "doc_id": doc.get("id", f"doc_{doc_idx}"),
                    "title": doc.get("title", ""),
                    "chunk_id": chunk_idx,
                    "text": chunk,
                }
            )
            vectors.append(embed_text(chunk))

    if vectors:
        embeddings = np.vstack(vectors).astype(np.float32)
        emb_out = embeddings.tolist()
    else:
        emb_out = []

    return {"embeddings": emb_out, "passages": passages}


@app.post("/embed_query")
def embed_query(req: EmbedQueryRequest) -> dict[str, Any]:
    query = req.query or ""
    return {"embedding": embed_text(query).tolist()}


@app.post("/generate")
def generate(req: GenerateRequest) -> dict[str, str]:
    answer = best_context_line(req.question, req.context)
    return {"answer": answer}
