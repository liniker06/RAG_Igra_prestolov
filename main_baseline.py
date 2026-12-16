# -*- coding: utf-8 -*-
import sys
import time
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ingestion import load_corpus, build_quality_report
from chunking import build_final_chunks
from embeddings import EmbeddingLayer
from retrieval import LoreRetriever
from context_builder import build_neighbor_index, make_context
from generation import count_qwen_tokens

pd.set_option("display.max_colwidth", 100)
pd.set_option("display.width", 1000)

EVALUATION_SET = [
    {"question": "Как появились Первые Люди и чем закончилась их война с Детьми Леса?", "evidence": "острове ликов"},
    {"question": "Каких трёх драконов использовали Эйгон и его сестры при Завоевании?", "evidence": "балерион"},
    {"question": "Почему началось Восстание Роберта и кто убил принца Рейгара?", "evidence": "трезубец"},
    {"question": "Кто стоял за отравлением короля Джоффри на Пурпурной Свадьбе?", "evidence": "оленны тирелл"},
    {"question": "Как звали меч, который Джон Сноу подарил Арье, и как звали её лютоволчицу?", "evidence": "нимерия"},
    {"question": "Где Арья Старк проходила обучение на Безликого?", "evidence": "браавосе"},
    {"question": "Что лесная ведьма Мэгги предсказала юной Серсее про её детей?", "evidence": "золотые саваны"},
    {"question": "Кто была первой женой Тириона Ланнистера, на которой он тайно женился в 16 лет?", "evidence": "тиш"},
    {"question": "Какой должностью Тайвин назначил руководить повзрослевшего Тириона в Утёсе Кастерли?", "evidence": "канализац"},
    {"question": "Кто был режиссёром эпизода Battle of the Bastards и сколько зрителей его посмотрели?", "evidence": "sapochnik"},
    {"question": "Как назывался древний фамильный меч дома Старков из валирийской стали и каков их девиз?", "evidence": "зима близко"},
    {"question": "Какой официальный девиз дома Ланнистеров и кто считается их легендарным основателем?", "evidence": "услышь мой рёв"},
    {"question": "Кто предвидел Рок Валирии во сне и убедил семью Таргариенов перебраться на Драконий Камень?", "evidence": "дейнис сновидица"},
    {"question": "Каков девиз дома Грейджоев и как называется их родовой замок на Железных островах?", "evidence": "мы не сеем"},
    {"question": "Каким по счёту лордом-командующим Ночного дозора был Джон Сноу и где он родился?", "evidence": "998-й"},
]

NO_ANSWER_QUESTIONS = [
    "Какой официальный девиз у дома Мартеллов из Дорна?",
    "Сколько сезонов длилась зима после Первой Длинной Ночи?",
    "Кто выиграл чемпионат мира по футболу в Королевской Гавани?",
    "Какой курс биткоина в Староместе?",
]


def first_hit_rank(df: pd.DataFrame, evidence: str) -> int | None:
    if df.empty:
        return None
    ev = evidence.lower()
    for _, row in df.iterrows():
        if ev in str(row["text"]).lower():
            return int(row["rank"])
    return None


def main():
    print("=" * 100)
    print("ШАГ 1. INGESTION И PARSING ДОКУМЕНТОВ")
    print("=" * 100)
    parsed_docs = load_corpus("data")
    quality_df = build_quality_report(parsed_docs)
    print(quality_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("ШАГ 2. CHUNKING И ЭМБЕДДИНГИ")
    print("=" * 100)
    final_chunks = build_final_chunks(parsed_docs, chunk_size=65, chunk_overlap=15)
    word_counts = [len(c["text"].split()) for c in final_chunks]
    print(
        f"Сформировано final_chunks: {len(final_chunks)} | "
        f"avg_words={np.mean(word_counts):.1f} | max_words={max(word_counts)}"
    )
    print("Распределение по файлам:", pd.Series([c["source"] for c in final_chunks]).value_counts().to_dict())
    print("Распределение по канону:", pd.Series([c["canon"] for c in final_chunks]).value_counts().to_dict())

    embedding_layer = EmbeddingLayer("multilingual-e5-small (Selected)")
    retriever = LoreRetriever(final_chunks, embedding_layer, storage_path="qdrant_storage")

    try:
        print("\n" + "=" * 100)
        print("ШАГ 3. СРАВНЕНИЕ RETRIEVAL: DENSE vs BM25 vs HYBRID vs HYBRID+RERANK")
        print("=" * 100)
        methods = [
            ("Dense (Qdrant)", {"method": "dense", "use_rerank": False}),
            ("BM25 (pymorphy3)", {"method": "bm25", "use_rerank": False}),
            ("Hybrid (RRF)", {"method": "hybrid", "use_rerank": False}),
            ("Hybrid + Rerank", {"method": "hybrid", "use_rerank": True, "candidate_k": 8}),
        ]

        summary_rows = []
        for label, params in methods:
            ranks, latencies = [], []
            for item in EVALUATION_SET:
                t0 = time.perf_counter()
                res = retriever.retrieve(item["question"], k=5, **params)
                latencies.append((time.perf_counter() - t0) * 1000)
                ranks.append(first_hit_rank(res, item["evidence"]))

            n = len(ranks)
            summary_rows.append({
                "Метод": label,
                "Hit@1": round(sum(r == 1 for r in ranks) / n, 4),
                "Hit@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 4),
                "MRR@5": round(sum(1.0 / r for r in ranks if r is not None and r <= 5) / n, 4),
                "Медиана мс": round(float(np.median(latencies)), 1),
            })

        print(pd.DataFrame(summary_rows).to_string(index=False))

        print("\n" + "=" * 100)
        print("ШАГ 4. ФИЛЬТРЫ МЕТАДАННЫХ И КАЛИБРОВКА SCORE_THRESHOLD")
        print("=" * 100)
        filter_q = "Что произошло с Нимерией по дороге в столицу?"
        filtered = retriever.retrieve(filter_q, k=2, method="hybrid", filters={"source": "Арья Старк.md"}, use_rerank=False)
        print(f"Фильтр source='Арья Старк.md' для вопроса '{filter_q}':")
        print(filtered[["rank", "score", "chunk_id", "source", "section"]].to_string(index=False))

        ans_top1 = [float(retriever.retrieve(it["question"], k=1, method="dense").iloc[0]["score"]) for it in EVALUATION_SET]
        no_top1 = [float(retriever.retrieve(q, k=1, method="dense").iloc[0]["score"]) for q in NO_ANSWER_QUESTIONS]
        print(f"\nDense top-1 score (answerable, n={len(ans_top1)}): min={min(ans_top1):.4f}, max={max(ans_top1):.4f}, mean={np.mean(ans_top1):.4f}")
        print(f"Dense top-1 score (no_answer,  n={len(no_top1)}):  min={min(no_top1):.4f}, max={max(no_top1):.4f}, mean={np.mean(no_top1):.4f}")

        th_rows = []
        for th in (0.78, 0.80, 0.82, 0.84, 0.845, 0.85):
            fr = sum(s < th for s in ans_top1)
            fa = sum(s >= th for s in no_top1)
            th_rows.append({"threshold": th, "false_reject": fr, "false_accept": fa, "total_errors": fr + fa})
        print(pd.DataFrame(th_rows).to_string(index=False))

        print("\n" + "=" * 100)
        print("ШАГ 5. CONTEXT CONSTRUCTION: A vs B vs C vs C_bi vs C_next2")
        print("=" * 100)
        neighbor_index = build_neighbor_index(final_chunks)
        ctx_q = EVALUATION_SET[4]["question"]
        cands = retriever.retrieve(ctx_q, k=6, method="hybrid", candidate_k=8, use_rerank=True).to_dict(orient="records")

        cands_with_dup = [cands[0], {**cands[0], "chunk_id": "dup_copy"}] + cands[1:]
        ctx_rows = []
        for mode in ("A", "B", "C", "C_bi", "C_next2"):
            pkg = make_context(
                cands_with_dup,
                mode=mode,
                top_n=3,
                budget=750,
                count_fn=count_qwen_tokens,
                neighbors=neighbor_index,
            )
            ctx_rows.append({
                "Режим": mode,
                "Чанки в контексте": [c["chunk_id"] for c in pkg["selected"]],
                "Токены Qwen": f"{pkg['used']}/{pkg['budget']}",
                "Удалено дублей": pkg["removed_duplicates"],
                "Не вошли (бюджет)": pkg["dropped"],
            })
        print(f"Проверка упаковки контекста на вопросе: '{ctx_q}'")
        print(pd.DataFrame(ctx_rows).to_string(index=False))

        print("\n" + "=" * 100)
        print("ВСЕ ЭТАПЫ ПАЙПЛАЙНА УСПЕШНО ПРОЙДЕНЫ!")
        print("=" * 100)
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
