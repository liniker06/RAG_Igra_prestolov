# -*- coding: utf-8 -*-
"""
ГЛАВНЫЙ ФАЙЛ ЗАПУСКА BASELINE-ПРОЕКТА (Занятия №2–6)
Тема проекта: Лор-мастер по вселенной «Игры Престолов» и/или «Дома Дракона»

Запуск в PyCharm:
1. Установите зависимости в терминале PyCharm:
   pip install sentence-transformers faiss-cpu qdrant-client python-docx pymupdf pandas numpy
2. Запустите этот файл (main_baseline.py).
   Он последовательно выполнит все этапы пайплайна и выведет готовые таблицы и метрики для показа преподавателю на созвоне.
"""

import pandas as pd
from ingestion import load_corpus, build_quality_report
from chunking import build_final_chunks, compare_chunking_strategies
from embeddings import EmbeddingLayer, benchmark_embedding_models
from retrieval import LoreRetriever

pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 1000)


# Эталонный набор тестовых вопросов по нашему корпусу Вестероса (Answerable)
EVALUATION_SET = [
    {
        "question": "Как появились Первые Люди, и как они связались с Детьми Леса?",
        "evidence": "Договора на Острове Ликов"
    },
    {
        "question": "Каких трех драконов использовали Эйгон и его сестры при Завоевании?",
        "evidence": "Балерион"
    },
    {
        "question": "Почему началось Восстание Роберта и кто убил принца Рейгара?",
        "evidence": "Трезубец"
    },
    {
        "question": "Какие тайные договоренности стояли за Красной Свадьбой помимо мести Робу Старку?",
        "evidence": "Тайвина Ланнистера"
    },
    {
        "question": "Кто стоял за отравлением короля Джоффри на Пурпурной Свадьбе?",
        "evidence": "Петира Бейлиша"
    },
    {
        "question": "Кто уничтожил Короля Ночи в битве за Винтерфелл?",
        "evidence": "Арья Старк"
    }
]

# Вопросы, ответа на которые в стартовом документе нет (No-answer вопросы для калибровки Threshold на Занятии №6)
NO_ANSWER_QUESTIONS = [
    "Какую роль Железный банк Браавоса сыграл в финансовом крахе дома Ланнистеров?",
    "Какова была истинная роль Трехглазого Ворона и почему у Брана была предрасположенность?",
    "Кто выиграл чемпионат мира по футболу в Королевской Гавани?",
    "Какой курс биткоина в Староместе?"
]


def main():
    print("=" * 100)
    print("ШАГ 1. INGESTION И PARSING ДОКУМЕНТОВ (ЗАНЯТИЕ №3)")
    print("=" * 100)
    parsed_docs = load_corpus("data")
    quality_df = build_quality_report(parsed_docs)
    print(quality_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("ШАГ 2. ЧАНКИНГ И ВЫБОР СТРАТЕГИИ (ЗАНЯТИЕ №4)")
    print("=" * 100)
    chunk_comparison_df = compare_chunking_strategies(parsed_docs)
    print("Сравнение стратегий чанкинга на корпусе Вестероса:")
    print(chunk_comparison_df.to_string(index=False))

    final_chunks = build_final_chunks(parsed_docs, chunk_size=65, chunk_overlap=15)
    print(f"\nСформировано final_chunks: {len(final_chunks)}")
    for ch in final_chunks[:3]:
        print(f"  [{ch['chunk_id']}] ({ch['canon']}) -> {ch['text'][:120]}...")

    print("\n" + "=" * 100)
    print("ШАГ 3. ЭМБЕДДИНГИ И СРАВНЕНИЕ МОДЕЛЕЙ (ЗАНЯТИЕ №5)")
    print("=" * 100)
    # По умолчанию инициализируем выбранную модель (при желании на созвоне можно раскомментировать полный бенчмарк 3 моделей)
    selected_model_label = "multilingual-e5-small (Selected)"
    print(f"Загрузка выбранной модели эмбеддингов: {selected_model_label}...")
    embedding_layer = EmbeddingLayer(selected_model_label)
    print(f"Размерность вектора: {embedding_layer.dimension} | Лимит токенов: {embedding_layer.max_seq_length}")

    print("\n" + "=" * 100)
    print("ШАГ 4. ВЕКТОРНЫЙ ПОИСК, QDRANT, ФИЛЬТРЫ И THRESHOLD (ЗАНЯТИЕ №6)")
    print("=" * 100)
    retriever = LoreRetriever(final_chunks, embedding_layer)

    # 1. Сравнение NumPy vs FAISS vs Qdrant
    sample_q = "Как появились Первые Люди, и как они связались с Детьми Леса?"
    print(f"\nПроверка эквивалентности поиска по запросу: '{sample_q}'")
    print("--- Qdrant retrieve (top-2) ---")
    print(retriever.retrieve(sample_q, k=2)[["rank", "score", "chunk_id", "section", "canon"]].to_string(index=False))

    # 2. Демонстрация полезного фильтра по метаданным (Книжный канон vs Сериал)
    canon_q = "Как люди сражались с Белыми Ходоками на Севере?"
    print(f"\nДемонстрация фильтра метаданных по запросу: '{canon_q}'")
    print("-> Без фильтра (попадает сериальный канон с Королем Ночи и Арьей):")
    print(retriever.retrieve(canon_q, k=2)[["rank", "score", "chunk_id", "canon", "section"]].to_string(index=False))

    print("-> С фильтром filters={'canon': 'book_and_show'} (остается только канон книг и Первая Длинная Ночь):")
    print(retriever.retrieve(canon_q, k=2, filters={"canon": "book_and_show"})[["rank", "score", "chunk_id", "canon", "section"]].to_string(index=False))

    # 3. Оценка Hit@k для подбора оптимального k
    print("\nПодбор параметра k (метрика Hit@k на тестовом наборе):")
    k_rows = []
    for k_val in [1, 2, 3, 5]:
        hits = []
        for item in EVALUATION_SET:
            res = retriever.retrieve(item["question"], k=k_val)
            combined_text = " ".join(res["text"].tolist()).lower()
            hits.append(int(item["evidence"].lower() in combined_text))
        k_rows.append({"k": k_val, "Hit@k": round(sum(hits) / len(hits), 2)})
    print(pd.DataFrame(k_rows).to_string(index=False))

    # 4. Калибровка score_threshold (Answerable vs No-Answer)
    print("\nРаспределение top-1 score для калибровки порога отсечения (score_threshold):")
    thresh_rows = []
    for item in EVALUATION_SET:
        res = retriever.retrieve(item["question"], k=1)
        thresh_rows.append({
            "group": "answerable",
            "question": item["question"],
            "top1_score": round(float(res.iloc[0]["score"]), 3)
        })
    for q in NO_ANSWER_QUESTIONS:
        res = retriever.retrieve(q, k=1)
        thresh_rows.append({
            "group": "no_answer",
            "question": q,
            "top1_score": round(float(res.iloc[0]["score"]), 3)
        })
    score_df = pd.DataFrame(thresh_rows).sort_values("top1_score", ascending=False)
    print(score_df.to_string(index=False))

    print("\n" + "=" * 100)
    print("BASELINE ПАЙПЛАЙН УСПЕШНО ВЫПОЛНЕН И ГОТОВ К ЗАЩИТЕ!")
    print("=" * 100)


if __name__ == "__main__":
    main()
