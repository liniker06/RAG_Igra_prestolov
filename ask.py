# -*- coding: utf-8 -*-
import sys
from ingestion import load_corpus

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from chunking import build_final_chunks
from embeddings import EmbeddingLayer
from retrieval import LoreRetriever
from context_builder import build_neighbor_index, make_context, unknown_citations
from generation import active_backend, build_prompt, count_qwen_tokens, generate_answer


def start_interactive_rag():
    print("Инициализация RAG-пайплайна...")
    docs = load_corpus("data")
    chunks = build_final_chunks(docs, chunk_size=65, chunk_overlap=15)
    neighbor_index = build_neighbor_index(chunks)

    embedding_layer = EmbeddingLayer("multilingual-e5-small (Selected)")
    retriever = LoreRetriever(chunks, embedding_layer, storage_path="qdrant_storage")

    print("\n" + "=" * 80)
    print(f"ЛОР-МАСТЕР ГОТОВ! (Документов: {len(docs)}, чанков: {len(chunks)})")
    print(f"Генератор: {active_backend()}")
    print("Поиск: Hybrid (Qdrant + BM25) + CrossEncoder Rerank + Context Construction (C_next2)")
    print("Для выхода введите: выход / exit / quit")
    print("=" * 80)

    try:
        while True:
            question = input("\nТвой вопрос: ").strip()
            if not question or question.lower() in {"выход", "exit", "quit", "q"}:
                print("До встречи в Семи Королевствах!")
                break

            results_df = retriever.retrieve(
                question,
                k=5,
                method="hybrid",
                candidate_k=8,
                score_threshold=0.845,
                use_rerank=True,
            )

            if results_df.empty:
                print("-> Лор-мастер: В текущих хрониках нет информации по этому вопросу.")
                continue

            candidates = results_df.to_dict(orient="records")
            package = make_context(
                candidates,
                mode="C_next2",
                top_n=3,
                budget=750,
                count_fn=count_qwen_tokens,
                neighbors=neighbor_index,
            )

            messages = build_prompt(question, package)
            print("\n[Обращение к архивам Цитадели... Генерация ответа...]")
            answer = generate_answer(messages, max_new_tokens=400)
            bad_cites = unknown_citations(answer, package)

            print("\n" + "-" * 80)
            print(f"ОТВЕТ ЛОР-МАСТЕРА:\n{answer}")
            print("-" * 80)
            print(f"Контекст: {package['used']}/{package['budget']} токенов | Использованные источники:")
            for label, ch in package["references"].items():
                score_val = ch.get("reranker_score", ch.get("score", 0.0))
                print(f"  [{label}] {ch['chunk_id']} | {ch['source']} | {ch['section']} (score={score_val:.3f})")
            if bad_cites:
                print(f"Предупреждение: модель указала несуществующие ссылки: {bad_cites}")
    finally:
        retriever.close()


if __name__ == "__main__":
    start_interactive_rag()
