from __future__ import annotations
import os
import json
from typing import List, Dict, Tuple
import math

# pip install openai numpy
import numpy as np

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

EMB_MODEL = os.getenv("OPENAI_EMB_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
_client = OpenAI() if (OPENAI_API_KEY and OpenAI is not None) else None

def _vec(x: List[float]) -> np.ndarray:
    return np.array(x, dtype="float32")

def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def _record_text(r: Dict) -> str:
    gen = (r.get("generated") or {})
    parts = [
        str(r.get("name") or ""),
        str(r.get("address") or ""),
        str(r.get("region") or ""),
        str(r.get("segment") or ""),
        str(r.get("category_raw") or ""),
        str(gen.get("seo_description") or ""),
    ]
    return " ".join(parts).strip()

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Эмбеддинги через OpenAI; если нет ключа — вернём пустые списки."""
    if _client is None or not texts:
        print(f"Warning: OpenAI client not initialized or texts empty. Returning empty embeddings.")
        return [[] for _ in texts]
    resp = _client.embeddings.create(model=EMB_MODEL, input=texts)
    return [d.embedding for d in resp.data]

def build_index(records: List[Dict]) -> Tuple[List[Dict], np.ndarray]:
    """Возвращает (те же записи, матрица эмбеддингов)."""
    if not records:
        print("Warning: No records provided to build_index. Returning empty index.")
        return records, np.zeros((0,))
    texts = [_record_text(r) for r in records]
    embs = embed_texts(texts)
    if not embs or all(len(e) == 0 for e in embs):
        print(f"Warning: Empty or invalid embeddings. Returning zeros matrix. Embs: {embs}")
        return records, np.zeros((len(records), 1))  # Дефолтная матрица с размером по количеству записей
    M = np.vstack([_vec(e) if e else np.zeros((1,), dtype="float32") for e in embs])
    return records, M

def search(records: List[Dict], M: np.ndarray, query: str, top_k: int = 30) -> List[Tuple[float, Dict]]:
    """Возвращает top_k [(score, record)] по косинусу. Fallback: простые ключи."""
    if query.strip() == "":
        return [(0.0, r) for r in records]

    # Если нет эмбеддингов — fallback на ключевую фильтрацию
    if M.ndim == 1 or M.size == 0:
        q = query.lower().replace(",", " ")
        keys = [w for w in q.split() if w]
        out = []
        for r in records:
            text = (_record_text(r)).lower()
            ok = all(k in text for k in keys)
            if ok: out.append((1.0, r))
        return out[:top_k]

    # Эмбеддинг запроса
    q_embs = embed_texts([query])
    if not q_embs or not q_embs[0]:
        print("Warning: Query embedding failed. Using fallback.")
        return [(0.0, r) for r in records]
    qv = _vec(q_embs[0])

    scores = []
    for i, r in enumerate(records):
        rv = M[i]
        rv = rv if rv.ndim == 1 else rv.reshape(-1)
        s = _cos(qv, rv) if rv.size > 0 else 0.0
        scores.append((s, r))
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_k]