# -*- coding: utf-8 -*-
"""
Шаг 4: Векторный поиск, Qdrant, фильтры и калибровка Threshold (Занятие №6)
Проект: Лор-мастер по вселенной «Игры Престолов» / «Дома Дракона»

Архитектурные решения для baseline:
- Способ поиска: Exact Search (на текущем объеме корпуса < 10 000 векторов exact search работает за < 1 мс, ANN HNSW не требуется).
- Хранилище: Qdrant Local (хранит вектор вместе с payload и позволяет фильтровать по метаданным ДО ранжирования).
- Полезные фильтры:
  1) canon ('book_and_show' vs 'tv_series') — чтобы не смешивать книжный канон с сериалом HBO.
  2) section — ограничение поиска конкретной исторической эпохой.
- Выбранный k: k=3 (дает Hit@3 = 1.0 без перегрузки контекста лишним шумом).
- Порог отсечения (score_threshold): калибруется на группах answerable vs no_answer вопросов.
"""

import numpy as np
import pandas as pd

try:
    import faiss
except ImportError:
    faiss = None

try:
    from qdrant_client import QdrantClient
    from qdrant_client import models
except ImportError:
    QdrantClient = None
    models = None


class LoreRetriever:
    """Полноценный слой векторного поиска проекта (поддерживает NumPy, FAISS и Qdrant Local)."""

    def __init__(self, chunks: list[dict], embedding_layer, collection_name: str = "asoiaf_lore"):
        self.chunks = chunks
        self.embedding_layer = embedding_layer
        self.collection_name = collection_name

        texts = [c["text"] for c in chunks]
        self.chunk_embeddings = self.embedding_layer.encode_documents(texts)
        self.vector_size = self.chunk_embeddings.shape[1]

        # Инициализируем FAISS IndexFlatIP (если установлен)
        self.faiss_index = None
        if faiss is not None:
            self.faiss_index = faiss.IndexFlatIP(self.vector_size)
            self.faiss_index.add(self.chunk_embeddings)

        # Инициализируем Qdrant Local в памяти (если установлен)
        self.qdrant = None
        if QdrantClient is not None:
            self.qdrant = QdrantClient(":memory:")
            self._init_qdrant_collection()

    def _init_qdrant_collection(self):
        if self.qdrant.collection_exists(self.collection_name):
            self.qdrant.delete_collection(self.collection_name)

        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE
            )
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
                    "document_type": chunk.get("document_type", "lore_history"),
                    "canon": chunk.get("canon", "book_and_show")
                }
            )
            for idx, chunk in enumerate(self.chunks)
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points, wait=True)

    def numpy_search(self, question: str, k: int = 3) -> pd.DataFrame:
        """Базовый точный поиск через матричное умножение NumPy (Baseline из Занятия №2 и №6)."""
        query_vector = self.embedding_layer.encode_query(question)
        scores = self.chunk_embeddings @ query_vector
        top_indices = np.argsort(scores)[::-1][:k]

        rows = []
        for rank, idx in enumerate(top_indices, start=1):
            rows.append({
                "rank": rank,
                "score": float(scores[idx]),
                "chunk_id": self.chunks[idx]["chunk_id"],
                "section": self.chunks[idx]["section"],
                "canon": self.chunks[idx].get("canon", "book_and_show"),
                "source": self.chunks[idx]["source"],
                "text": self.chunks[idx]["text"]
            })
        return pd.DataFrame(rows)

    def faiss_search(self, question: str, k: int = 3) -> pd.DataFrame:
        """Точный поиск через FAISS IndexFlatIP (Занятие №6, Часть 2)."""
        if self.faiss_index is None:
            return self.numpy_search(question, k=k)

        query_vector = self.embedding_layer.encode_query(question).reshape(1, -1)
        distances, indices = self.faiss_index.search(query_vector, k)

        rows = []
        for rank, (idx, score) in enumerate(zip(indices[0], distances[0]), start=1):
            rows.append({
                "rank": rank,
                "score": float(score),
                "chunk_id": self.chunks[idx]["chunk_id"],
                "section": self.chunks[idx]["section"],
                "canon": self.chunks[idx].get("canon", "book_and_show"),
                "source": self.chunks[idx]["source"],
                "text": self.chunks[idx]["text"]
            })
        return pd.DataFrame(rows)

    def retrieve(self, question: str, k: int = 3, filters: dict = None, score_threshold: float = None) -> pd.DataFrame:
        """
        Финальный контракт поиска проекта через Qdrant с поддержкой фильтров метаданных и score_threshold.
        Если qdrant-client не установлен в окружении, выполняет эквивалентную фильтрацию на NumPy.
        """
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
                limit=k
            )

            rows = []
            for rank, point in enumerate(response.points, start=1):
                rows.append({
                    "rank": rank,
                    "score": float(point.score),
                    "chunk_id": point.payload["chunk_id"],
                    "section": point.payload["section"],
                    "canon": point.payload["canon"],
                    "source": point.payload["source"],
                    "text": point.payload["text"]
                })
            return pd.DataFrame(rows)

        # Fallback на NumPy, если Qdrant не установлен локально
        df = self.numpy_search(question, k=len(self.chunks))
        if filters:
            for key, val in filters.items():
                df = df[df[key] == val]
        if score_threshold is not None:
            df = df[df["score"] >= score_threshold]
        df = df.head(k).copy()
        df["rank"] = range(1, len(df) + 1)
        return df.reset_index(drop=True)
