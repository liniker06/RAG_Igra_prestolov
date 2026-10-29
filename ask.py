# -*- coding: utf-8 -*-
"""
Интерактивный чат с базой знаний (Лор-мастер по вселенной «Игры Престолов»)
Запусти этот файл в PyCharm, чтобы задавать свои вопросы напрямую в консоли!
"""

from ingestion import load_corpus
from chunking import build_final_chunks
from embeddings import EmbeddingLayer
from retrieval import LoreRetriever


def start_interactive_search():
    print("Загрузка базы знаний Вестероса...")
    # 1. Загружаем документы и режем на чанки
    docs = load_corpus("data")
    chunks = build_final_chunks(docs, chunk_size=65, chunk_overlap=15)

    # 2. Загружаем модель эмбеддингов и инициализируем Qdrant
    embedding_layer = EmbeddingLayer("multilingual-e5-small (Selected)")
    retriever = LoreRetriever(chunks, embedding_layer)

    print("\n" + "=" * 80)
    print("ЛОР-МАСТЕР ГОТОВ К РАБОТЕ!")
    print("Введи любой вопрос по вселенной (или напиши 'выход' для завершения).")
    print("=" * 80)

    while True:
        question = input("\nТвой вопрос: ").strip()
        if not question or question.lower() in {"выход", "exit", "quit", "q"}:
            print("До встречи в Семи Королевствах!")
            break

        # Ищем топ-3 подходящих фрагмента с порогом отсечения слабых результатов
        results = retriever.retrieve(
            question=question,
            k=3,
            score_threshold=0.78
        )

        if results.empty:
            print("-> В текущих хрониках нет информации по этому вопросу (score ниже порога).")
        else:
            print(f"\nНайдено совпадений: {len(results)}")
            for _, row in results.iterrows():
                print("-" * 80)
                print(f"[{row['rank']}] Score: {row['score']:.3f} | Канон: {row['canon']} | Источник: {row['source']}")
                print(f"Текст: {row['text']}")


if __name__ == "__main__":
    start_interactive_search()
