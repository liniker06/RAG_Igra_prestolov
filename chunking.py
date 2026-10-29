# -*- coding: utf-8 -*-
"""
Шаг 2: Чанкинг документов (Занятие №4)
Проект: Лор-мастер по вселенной «Игры Престолов» / «Дома Дракона»

Результаты экспериментов (Занятие №4):
1. Fixed word (без overlap) — рвет предложения посередине и теряет название эпохи.
2. Sentence chunking — слишком мелкие фрагменты, причинно-следственная связь войн теряется.
3. Paragraph chunking — дает неравномерные куски (заголовки отдельно от текста).
4. ИТОГОВЫЙ ВЫБОР (Structure-Aware + Recursive с overlap):
   - Делим документ по смысловым секциям/эпохам ('1. Введение...', '2. Завоевание Эйгона...' и т.д.).
   - Внутри секции режем рекурсивно (chunk_size=65 слов, overlap=15 слов), чтобы не превышать лимит токенов модели.
   - К каждому дочернему чанку прикрепляем название эпохи и метаданные канона (книги vs сериал).
"""

import re
import numpy as np
import pandas as pd


def fixed_word_chunking(documents: list[dict], chunk_size: int = 45, overlap: int = 0) -> list[dict]:
    """Базовый чанкинг фиксированным окном (для сравнения со стратегией проекта)."""
    step = chunk_size - overlap
    chunks = []
    for doc_id, doc in enumerate(documents):
        words = doc["text"].split()
        chunk_id = 0
        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]
            if not chunk_words:
                continue
            chunks.append({
                "chunk_id": f"fixed_{doc_id}_{chunk_id}",
                "source": doc["source"],
                "section": "unknown",
                "canon": "book_and_show",
                "text": " ".join(chunk_words),
                "strategy": f"fixed_{chunk_size}_overlap_{overlap}"
            })
            chunk_id += 1
            if start + chunk_size >= len(words):
                break
    return chunks


def split_into_recursive_words(text: str, chunk_size: int = 65, overlap: int = 15) -> list[str]:
    """
    Рекурсивное разбиение секции: сначала по абзацам/предложениям,
    собирая фрагменты до chunk_size слов с сохранением overlap.
    """
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]
    chunks = []
    current_words = []

    for sent in sentences:
        sent_words = sent.split()
        if len(current_words) + len(sent_words) <= chunk_size or not current_words:
            current_words.extend(sent_words)
        else:
            chunks.append(" ".join(current_words))
            current_words = current_words[-overlap:] + sent_words if overlap > 0 else sent_words

    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def detect_canon_type(section_title: str, text: str) -> str:
    """
    Определяет канон фрагмента для фильтрации в векторной БД (Занятие №6).
    Раздел 5 с Королем Ночи и убийством от руки Арьи Старк — это сериальный канон HBO.
    """
    lowered = (section_title + " " + text).lower()
    if "король ночи" in lowered or "короля ночи" in lowered or "суровом доме" in lowered:
        return "tv_series"
    return "book_and_show"


def build_final_chunks(documents: list[dict], chunk_size: int = 65, chunk_overlap: int = 15) -> list[dict]:
    """
    Итоговый чанкинг проекта (Structure-Aware + Recursive).
    Возвращает список final_chunks для передачи в слой эмбеддингов и Qdrant.
    """
    final_chunks = []
    global_idx = 0

    for doc in documents:
        # Делим по нумерованным разделам ("1. Введение...", "2. Завоевание Эйгона..." и т.д.)
        raw_sections = re.split(r'(?=\n\d+\.\s)', "\n" + doc["text"].strip())

        for sec in raw_sections:
            sec = sec.strip()
            if not sec:
                continue

            lines = [line.strip() for line in sec.splitlines() if line.strip()]
            if not lines:
                continue

            # Если первая строка начинается с цифры — это заголовок эпохи
            if re.match(r'^\d+\.\s', lines[0]):
                heading = lines[0]
                body_text = " ".join(lines[1:])
            else:
                heading = "Введение и общие сведения"
                body_text = " ".join(lines)

            if not body_text:
                continue

            sub_texts = split_into_recursive_words(body_text, chunk_size=chunk_size, overlap=chunk_overlap)
            for sub in sub_texts:
                canon_tag = detect_canon_type(heading, sub)
                searchable_text = f"Раздел: {heading}. {sub}"
                final_chunks.append({
                    "chunk_id": f"asoiaf_chunk_{global_idx:02d}",
                    "source": doc["source"],
                    "section": heading,
                    "document_type": "lore_history",
                    "canon": canon_tag,
                    "strategy": "structure_aware_recursive",
                    "text": searchable_text
                })
                global_idx += 1

    return final_chunks


def compare_chunking_strategies(documents: list[dict]) -> pd.DataFrame:
    """Сводная таблица сравнения стратегий чанкинга (для отчета на созвоне)."""
    strat_dict = {
        "fixed_45_no_overlap": fixed_word_chunking(documents, chunk_size=45, overlap=0),
        "fixed_45_overlap_15": fixed_word_chunking(documents, chunk_size=45, overlap=15),
        "structure_aware_recursive (FINAL)": build_final_chunks(documents, chunk_size=65, chunk_overlap=15),
    }
    rows = []
    for name, ch_list in strat_dict.items():
        word_counts = [len(c["text"].split()) for c in ch_list]
        rows.append({
            "strategy": name,
            "chunks_count": len(ch_list),
            "avg_words": round(float(np.mean(word_counts)), 1),
            "max_words": int(np.max(word_counts)),
            "min_words": int(np.min(word_counts)),
        })
    return pd.DataFrame(rows)
