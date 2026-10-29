# -*- coding: utf-8 -*-
"""
Шаг 3: Эмбеддинги и выбор модели (Занятие №5)
Проект: Лор-мастер по вселенной «Игры Престолов» / «Дома Дракона»

Результаты сравнения 3 моделей на Занятии №5:
1. sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (dim=384, max_seq_length=128) — базовая модель из RAG v0.
2. sentence-transformers/distiluse-base-multilingual-cased-v2 (dim=512, max_seq_length=128) — выше размерность, но маленький лимит токенов.
3. intfloat/multilingual-e5-small (dim=384, max_seq_length=512, префиксы 'query: ' и 'passage: ') —
   лучший выбор для длинных лор-чанков и мультиязычных источников (7kingdoms.ru + awoiaf.westeros.org).
"""

import time
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_CONFIGS = {
    "MiniLM-multilingual (RAG v0)": {
        "model_name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "query_prefix": "",
        "document_prefix": ""
    },
    "DistilUSE-multilingual": {
        "model_name": "sentence-transformers/distiluse-base-multilingual-cased-v2",
        "query_prefix": "",
        "document_prefix": ""
    },
    "multilingual-e5-small (Selected)": {
        "model_name": "intfloat/multilingual-e5-small",
        "query_prefix": "query: ",
        "document_prefix": "passage: "
    }
}


class EmbeddingLayer:
    """Единый интерфейс кодирования документов и запросов с поддержкой префиксов."""

    def __init__(self, config_key: str = "multilingual-e5-small (Selected)"):
        if config_key not in MODEL_CONFIGS:
            config_key = "MiniLM-multilingual (RAG v0)"
        self.config_key = config_key
        self.config = MODEL_CONFIGS[config_key]
        self.model_name = self.config["model_name"]
        self.query_prefix = self.config["query_prefix"]
        self.document_prefix = self.config["document_prefix"]

        self.model = SentenceTransformer(self.model_name, device=DEVICE)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.max_seq_length = self.model.max_seq_length

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        prepared = [self.document_prefix + t for t in texts]
        return self.model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")

    def encode_query(self, question: str) -> np.ndarray:
        prepared = self.query_prefix + question
        return self.model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")


def benchmark_embedding_models(chunks: list[dict], evaluation_set: list[dict]) -> pd.DataFrame:
    """
    Прогоняет одинаковый retrieval-эксперимент (Занятие №5) для сравнения моделей
    по метрикам Hit@1, Hit@3, времени кодирования и размерности.
    """
    texts = [c["text"] for c in chunks]
    stats_rows = []

    for label in MODEL_CONFIGS.keys():
        layer = EmbeddingLayer(label)
        start_t = time.perf_counter()
        doc_vectors = layer.encode_documents(texts)
        encode_sec = time.perf_counter() - start_t

        hits_1, hits_3 = [], []
        for item in evaluation_set:
            q_vec = layer.encode_query(item["question"])
            scores = doc_vectors @ q_vec
            ranked_indices = np.argsort(scores)[::-1]
            ranked_texts = [chunks[idx]["text"].lower() for idx in ranked_indices]

            evidence = item["evidence"].lower()
            correct_rank = None
            for r, txt in enumerate(ranked_texts, start=1):
                if evidence in txt:
                    correct_rank = r
                    break

            hits_1.append(int(correct_rank == 1))
            hits_3.append(int(correct_rank is not None and correct_rank <= 3))

        stats_rows.append({
            "model": label,
            "dimension": layer.dimension,
            "max_seq_length": layer.max_seq_length,
            "hit@1": round(float(np.mean(hits_1)), 2),
            "hit@3": round(float(np.mean(hits_3)), 2),
            "encode_sec": round(encode_sec, 3),
            "bytes_per_vec": layer.dimension * 4
        })

    return pd.DataFrame(stats_rows)
