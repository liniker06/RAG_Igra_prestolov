# -*- coding: utf-8 -*-
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import torch

try:
    import faiss
except ImportError:
    faiss = None

try:
    from qdrant_client import QdrantClient, models
except ImportError:
    QdrantClient = None
    models = None

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

try:
    import pymorphy3
except ImportError:
    pymorphy3 = None

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None


EDGE_PUNCTUATION = '.,:;!?()[]{}"«»“”'
PROJECT_ROOT = Path(__file__).resolve().parent

LORE_PROTECTED_WORDS = {
    "таргариен", "таргариенов", "таргариена", "таргариены",
    "тирелл", "тиреллов", "тиреллы", "оленна", "оленны",
    "баратеон", "баратеона", "баратеонов", "баратеоны",
    "ланнистер", "ланнистера", "ланнистеров", "ланнистеры",
    "грейджой", "грейджоев", "грейджои",
    "старк", "старка", "старков", "старки",
    "мартелл", "мартеллов", "мартеллы",
    "аррен", "арренов", "талли", "болтон", "болтонов", "фрей", "фреев",
    "сноу", "винтерфелл", "винтерфелла", "браавос", "браавосе",
    "визерион", "визериона", "балерион", "балериона",
    "вхагар", "мераксес", "дейнерис", "вейерис", "эйрис", "эйгон",
}

_MORPH = pymorphy3.MorphAnalyzer() if pymorphy3 is not None else None


@lru_cache(maxsize=50_000)
def _russian_lemma(token: str) -> str:
    if _MORPH is None or token in LORE_PROTECTED_WORDS:
        return token
    return _MORPH.parse(token)[0].normal_form


def tokenize_text(text: str, use_lemmas: bool = True) -> list[str]:
    result = []
    normalized = unicodedata.normalize("NFC", str(text)).casefold()
    for part in normalized.split():
        token = part.strip(EDGE_PUNCTUATION)
        if not token:
            continue
        if use_lemmas and re.fullmatch(r"[а-яё]+", token):
            result.append(_russian_lemma(token))
        else:
            result.append(token)
    return result


class LoreRetriever:
    def __init__(
        self,
        chunks: list[dict],
        embedding_layer,
        collection_name: str = "asoiaf_lore",
        storage_path: str | None = "qdrant_storage",
        reranker_model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        use_lemmas: bool = True,
    ):
        self.chunks = chunks
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}
        self.embedding_layer = embedding_layer
        self.collection_name = collection_name
        self.storage_path = storage_path
        self.reranker_model_name = reranker_model_name
        self.use_lemmas = use_lemmas

        self.vector_size = embedding_layer.dimension
        self.chunk_embeddings = None
        self.faiss_index = None
        self.qdrant = None
        self._reranker = None

        self._init_vector_storage()
        self._init_bm25()

    def _corpus_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.embedding_layer.model_name.encode("utf-8"))
        h.update(str(len(self.chunks)).encode("utf-8"))
        for c in self.chunks:
            h.update(str(c["chunk_id"]).encode("utf-8"))
            h.update(str(c.get("section", "")).encode("utf-8"))
            h.update(str(c.get("canon", "")).encode("utf-8"))
            h.update(c["text"].encode("utf-8"))
        return h.hexdigest()

    def _resolve_storage_dir(self) -> Path | None:
        if not self.storage_path or self.storage_path == ":memory:":
            return None
        p = Path(self.storage_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def _init_vector_storage(self):
        fingerprint = self._corpus_fingerprint()
        need_rebuild = True

        if QdrantClient is not None:
            storage_dir = self._resolve_storage_dir()
            if storage_dir is not None:
                storage_dir.mkdir(parents=True, exist_ok=True)
                meta_file = storage_dir / f"{self.collection_name}_fingerprint.json"
                try:
                    self.qdrant = QdrantClient(path=str(storage_dir))
                except RuntimeError:
                    print(f"[Info] Папка '{storage_dir}' занята другим процессом — переключаюсь на Qdrant ':memory:'.")
                    self.qdrant = QdrantClient(":memory:")
                    meta_file = None

                if meta_file is not None and meta_file.exists() and self.qdrant.collection_exists(self.collection_name):
                    try:
                        saved = json.loads(meta_file.read_text(encoding="utf-8"))
                        existing_count = self.qdrant.count(collection_name=self.collection_name, exact=True).count
                        if saved.get("fingerprint") == fingerprint and existing_count == len(self.chunks):
                            need_rebuild = False
                    except Exception:
                        need_rebuild = True
            else:
                self.qdrant = QdrantClient(":memory:")
                meta_file = None

            if need_rebuild:
                texts = [c["text"] for c in self.chunks]
                self.chunk_embeddings = self.embedding_layer.encode_documents(texts)
                self._upsert_qdrant()
                if self.storage_path and meta_file is not None:
                    meta_file.write_text(
                        json.dumps({"fingerprint": fingerprint, "chunks": len(self.chunks)}, indent=2),
                        encoding="utf-8",
                    )
        else:
            texts = [c["text"] for c in self.chunks]
            self.chunk_embeddings = self.embedding_layer.encode_documents(texts)

    def _ensure_numpy_matrix(self):
        if self.chunk_embeddings is None:
            texts = [c["text"] for c in self.chunks]
            self.chunk_embeddings = self.embedding_layer.encode_documents(texts)
        if faiss is not None and self.faiss_index is None:
            self.faiss_index = faiss.IndexFlatIP(self.vector_size)
            self.faiss_index.add(self.chunk_embeddings)

    def _upsert_qdrant(self):
        if self.qdrant.collection_exists(self.collection_name):
            self.qdrant.delete_collection(self.collection_name)

        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        points = [
            models.PointStruct(
                id=idx,
                vector=self.chunk_embeddings[idx].tolist(),
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "section": chunk["section"],
                    "parent_id": chunk.get("parent_id", chunk["source"]),
                    "part": int(chunk.get("part", 1)),
                    "document_type": chunk.get("document_type", "lore_history"),
                    "canon": chunk.get("canon", "book_and_show"),
                },
            )
            for idx, chunk in enumerate(self.chunks)
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points, wait=True)

    def _init_bm25(self):
        self.bm25_tokens = [tokenize_text(c["text"], use_lemmas=self.use_lemmas) for c in self.chunks]
        self.bm25_token_sets = [set(t) for t in self.bm25_tokens]
        self.bm25 = BM25Okapi(self.bm25_tokens, k1=1.5, b=0.75) if BM25Okapi is not None else None

    def _get_reranker(self):
        if self._reranker is None:
            if CrossEncoder is None:
                raise ImportError("Для реранкинга установите sentence-transformers.")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._reranker = CrossEncoder(self.reranker_model_name, device=device, max_length=256)
        return self._reranker

    def close(self):
        if self.qdrant is not None:
            self.qdrant.close()

    @staticmethod
    def _matches_filters(chunk: dict, filters: dict | None) -> bool:
        if not filters:
            return True
        return all(chunk.get(key) == val for key, val in filters.items())

    def _chunk_to_row(self, chunk: dict, rank: int, score: float, **extra) -> dict:
        return {
            "rank": rank,
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "section": chunk["section"],
            "parent_id": chunk.get("parent_id", chunk["source"]),
            "part": int(chunk.get("part", 1)),
            "canon": chunk.get("canon", "book_and_show"),
            "text": chunk["text"],
            **extra,
        }

    def numpy_search(self, question: str, k: int = 3) -> pd.DataFrame:
        self._ensure_numpy_matrix()
        query_vector = self.embedding_layer.encode_query(question)
        scores = self.chunk_embeddings @ query_vector
        top_indices = np.argsort(scores)[::-1][:k]
        rows = [self._chunk_to_row(self.chunks[idx], rank, scores[idx]) for rank, idx in enumerate(top_indices, start=1)]
        return pd.DataFrame(rows)

    def faiss_search(self, question: str, k: int = 3) -> pd.DataFrame:
        self._ensure_numpy_matrix()
        if self.faiss_index is None:
            return self.numpy_search(question, k=k)
        query_vector = self.embedding_layer.encode_query(question).reshape(1, -1)
        distances, indices = self.faiss_index.search(query_vector, k)
        rows = [
            self._chunk_to_row(self.chunks[int(idx)], rank, score)
            for rank, (idx, score) in enumerate(zip(indices[0], distances[0]), start=1)
        ]
        return pd.DataFrame(rows)

    def dense_search(
        self,
        question: str,
        k: int = 5,
        filters: dict | None = None,
        score_threshold: float | None = None,
    ) -> list[dict]:
        if k <= 0 or not question.strip():
            return []

        if self.qdrant is not None:
            query_vector = self.embedding_layer.encode_query(question)
            q_filter = None
            if filters:
                conditions = [
                    models.FieldCondition(key=key, match=models.MatchValue(value=val))
                    for key, val in filters.items()
                ]
                q_filter = models.Filter(must=conditions)

            response = self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_vector.tolist(),
                query_filter=q_filter,
                score_threshold=score_threshold,
                with_payload=True,
                limit=k,
            )
            return [
                self._chunk_to_row(point.payload, rank, point.score)
                for rank, point in enumerate(response.points, start=1)
            ]

        self._ensure_numpy_matrix()
        query_vector = self.embedding_layer.encode_query(question)
        scores = self.chunk_embeddings @ query_vector
        eligible = [
            i for i, ch in enumerate(self.chunks)
            if self._matches_filters(ch, filters)
            and (score_threshold is None or float(scores[i]) >= score_threshold)
        ]
        order = sorted(eligible, key=lambda i: (-float(scores[i]), self.chunks[i]["chunk_id"]))[:k]
        return [self._chunk_to_row(self.chunks[i], r, scores[i]) for r, i in enumerate(order, start=1)]

    def bm25_search(
        self,
        question: str,
        k: int = 5,
        filters: dict | None = None,
    ) -> list[dict]:
        if self.bm25 is None or k <= 0 or not question.strip():
            return []
        q_tokens = tokenize_text(question, use_lemmas=self.use_lemmas)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        eligible = [
            i for i, ts in enumerate(self.bm25_token_sets)
            if (ts & q_set) and self._matches_filters(self.chunks[i], filters)
        ]
        if not eligible:
            return []
        scores = self.bm25.get_scores(q_tokens)
        order = sorted(eligible, key=lambda i: (-float(scores[i]), self.chunks[i]["chunk_id"]))[:k]
        return [self._chunk_to_row(self.chunks[i], r, scores[i]) for r, i in enumerate(order, start=1)]

    @staticmethod
    def rrf_merge(rank_lists: list[list[dict]], k: int = 5, constant: int = 60) -> list[dict]:
        votes = defaultdict(float)
        meta = {}
        for hits in rank_lists:
            for rank, row in enumerate(hits, start=1):
                cid = row["chunk_id"]
                votes[cid] += 1.0 / (constant + rank)
                if cid not in meta:
                    meta[cid] = row
        order = sorted(votes, key=lambda cid: (-votes[cid], cid))[:k]
        return [{**meta[cid], "rank": r, "score": float(votes[cid])} for r, cid in enumerate(order, start=1)]

    def _passes_semantic_gate(
        self,
        question: str,
        filters: dict | None,
        score_threshold: float | None,
    ) -> bool:
        if score_threshold is None:
            return True
        top_dense = self.dense_search(question, k=1, filters=filters, score_threshold=None)
        return bool(top_dense) and float(top_dense[0]["score"]) >= score_threshold

    def hybrid_search(
        self,
        question: str,
        k: int = 5,
        candidate_k: int = 10,
        filters: dict | None = None,
        score_threshold: float | None = None,
        rrf_constant: int = 60,
    ) -> list[dict]:
        dense_hits = self.dense_search(question, k=candidate_k, filters=filters, score_threshold=None)
        if score_threshold is not None and (not dense_hits or float(dense_hits[0]["score"]) < score_threshold):
            return []
        bm25_hits = self.bm25_search(question, k=candidate_k, filters=filters)
        if not bm25_hits:
            return dense_hits[:k]
        return self.rrf_merge([dense_hits, bm25_hits], k=k, constant=rrf_constant)

    def rerank(self, question: str, candidates: list[dict], final_k: int = 3) -> list[dict]:
        if final_k <= 0 or not candidates:
            return []
        reranker = self._get_reranker()
        pairs = [(question, c["text"]) for c in candidates]
        scores = np.asarray(
            reranker.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
            )
        ).reshape(-1)

        rescored = []
        for cand, rr_score in zip(candidates, scores):
            rescored.append({
                **cand,
                "old_rank": int(cand["rank"]),
                "retrieval_score": float(cand["score"]),
                "reranker_score": float(rr_score),
            })
        rescored.sort(key=lambda x: (-x["reranker_score"], x["old_rank"], x["chunk_id"]))
        return [{**row, "rank": r} for r, row in enumerate(rescored[:final_k], start=1)]

    def retrieve(
        self,
        question: str,
        k: int = 3,
        filters: dict | None = None,
        score_threshold: float | None = None,
        method: str = "hybrid",
        candidate_k: int = 8,
        use_rerank: bool = False,
    ) -> pd.DataFrame:
        fetch_k = max(k, candidate_k) if use_rerank else k

        if method == "dense":
            candidates = self.dense_search(question, k=fetch_k, filters=filters, score_threshold=score_threshold)
        elif method == "bm25":
            if not self._passes_semantic_gate(question, filters, score_threshold):
                candidates = []
            else:
                candidates = self.bm25_search(question, k=fetch_k, filters=filters)
        elif method == "hybrid":
            candidates = self.hybrid_search(
                question,
                k=fetch_k,
                candidate_k=max(fetch_k, 10),
                filters=filters,
                score_threshold=score_threshold,
            )
        else:
            raise ValueError("method должен быть 'dense', 'bm25' или 'hybrid'")

        final_rows = self.rerank(question, candidates, final_k=k) if use_rerank else candidates[:k]
        return pd.DataFrame(final_rows)
