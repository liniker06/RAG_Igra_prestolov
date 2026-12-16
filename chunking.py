# -*- coding: utf-8 -*-
from pathlib import Path
import re
import numpy as np
import pandas as pd


def fixed_word_chunking(documents: list[dict], chunk_size: int = 45, overlap: int = 0) -> list[dict]:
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


def _split_long_unit(words: list[str], chunk_size: int, overlap: int) -> list[list[str]]:
    step = max(1, chunk_size - overlap)
    parts = []
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]
        if piece:
            parts.append(piece)
        if start + chunk_size >= len(words):
            break
    return parts


def split_into_recursive_words(text: str, chunk_size: int = 65, overlap: int = 15) -> list[str]:
    raw_units = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]
    units: list[list[str]] = []
    for unit in raw_units:
        w = unit.split()
        if len(w) > chunk_size:
            units.extend(_split_long_unit(w, chunk_size, overlap))
        elif w:
            units.append(w)

    chunks = []
    current_words: list[str] = []

    for unit_words in units:
        if not current_words:
            current_words.extend(unit_words)
        elif len(current_words) + len(unit_words) <= chunk_size:
            current_words.extend(unit_words)
        else:
            chunks.append(" ".join(current_words))
            tail = current_words[-overlap:] if overlap > 0 else []
            if len(tail) + len(unit_words) <= chunk_size:
                current_words = tail + unit_words
            else:
                keep = max(0, chunk_size - len(unit_words))
                current_words = (tail[-keep:] if keep > 0 else []) + unit_words

    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def detect_canon_type(source: str, section_title: str, text: str) -> str:
    sec_low = section_title.lower()
    full_low = f"{source} {section_title} {text}".lower()

    book_section_markers = (
        "в книгах",
        "песнь льда и огня",
        "книжный канон",
    )
    if any(marker in sec_low for marker in book_section_markers):
        return "books"

    tv_markers = (
        "король ночи", "короля ночи", "суровом доме",
        "сезон", "до событий сериала", "в сериале", "hbo",
        "battle of the bastards", "актриса:", "актёр:", "актер:",
        "сериал:", "первое появление:",
    )
    if any(marker in full_low for marker in tv_markers):
        return "tv_series"
    return "book_and_show"


def _split_document_sections(text: str, source: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    has_markdown_headers = any(re.match(r"^#{1,6}\s+", line.strip()) for line in lines)

    default_title = Path(source).stem if "/" not in source else source
    heading_stack: dict[int, str] = {1: default_title}
    sections: list[tuple[str, str]] = []
    current_heading = default_title
    current_lines: list[str] = []

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue

        md_match = re.match(r"^(#{1,6})\s+(.*)$", stripped) if has_markdown_headers else None
        num_match = re.match(r"^\d+\.\s+(.*)$", stripped) if not has_markdown_headers else None

        if md_match or num_match:
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines)))
                current_lines = []

            if md_match:
                level = len(md_match.group(1))
                clean_h = md_match.group(2).strip()
            else:
                level = 2
                clean_h = stripped

            heading_stack[level] = clean_h
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]

            chain = []
            for lvl in sorted(heading_stack):
                val = heading_stack[lvl]
                if val and (not chain or chain[-1] != val):
                    chain.append(val)
            current_heading = " — ".join(chain) if chain else clean_h
        else:
            current_lines.append(stripped)

    if current_lines:
        sections.append((current_heading, "\n".join(current_lines)))

    return sections


def build_final_chunks(documents: list[dict], chunk_size: int = 65, chunk_overlap: int = 15) -> list[dict]:
    final_chunks = []
    global_idx = 0

    for doc in documents:
        source = doc["source"]
        sections = _split_document_sections(doc["text"], source)

        for sec_idx, (heading, body_text) in enumerate(sections):
            if not body_text.strip():
                continue

            parent_id = f"{source}::sec_{sec_idx:03d}"
            sub_texts = split_into_recursive_words(body_text, chunk_size=chunk_size, overlap=chunk_overlap)

            for part_num, sub in enumerate(sub_texts, start=1):
                canon_tag = detect_canon_type(source, heading, sub)
                searchable_text = f"Раздел: {heading}. {sub}"
                final_chunks.append({
                    "chunk_id": f"asoiaf_chunk_{global_idx:04d}",
                    "source": source,
                    "section": heading,
                    "parent_id": parent_id,
                    "part": part_num,
                    "document_type": "lore_history",
                    "canon": canon_tag,
                    "strategy": "structure_aware_recursive",
                    "text": searchable_text,
                })
                global_idx += 1

    return final_chunks


def parent_child_chunking(documents: list[dict]) -> tuple[list[dict], dict]:
    children = []
    parents = {}
    global_child_id = 0

    for doc_id, doc in enumerate(documents):
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', doc["text"]) if s.strip()]

        for i, sentence in enumerate(sentences):
            start = max(0, i - 1)
            end = min(len(sentences), i + 2)
            parent_items = sentences[start:end]

            parent_id = f"{doc['source']}_parent_{start}_{end - 1}"

            if parent_id not in parents:
                parents[parent_id] = {
                    "parent_id": parent_id,
                    "source": doc["source"],
                    "text": " ".join(parent_items)
                }

            children.append({
                "chunk_id": f"child_{global_child_id}",
                "parent_id": parent_id,
                "source": doc["source"],
                "section": "unknown",
                "canon": "book_and_show",
                "text": sentence,
                "strategy": "parent_child_child"
            })
            global_child_id += 1

    return children, parents


def adjacent_sentence_similarities(text: str, embedding_layer) -> tuple[list[str], np.ndarray]:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]
    if len(sentences) < 2:
        return sentences, np.array([])

    embeddings = embedding_layer.encode_documents(sentences)
    similarities = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
    return sentences, similarities


def semantic_chunking(documents: list[dict], embedding_layer, boundary_percentile: int = 30) -> list[dict]:
    chunks = []
    global_chunk_id = 0

    for doc_id, doc in enumerate(documents):
        text = doc["text"]
        sentences, similarities = adjacent_sentence_similarities(text, embedding_layer)

        if len(sentences) <= 1:
            chunks.append({
                "chunk_id": f"semantic_{global_chunk_id}",
                "source": doc["source"],
                "section": "unknown",
                "canon": "book_and_show",
                "text": text,
                "strategy": "semantic"
            })
            global_chunk_id += 1
            continue

        threshold = np.percentile(similarities, boundary_percentile)
        current_sentences = []

        for i, sentence in enumerate(sentences):
            current_sentences.append(sentence)
            is_last = (i == len(sentences) - 1)
            is_boundary = (not is_last and similarities[i] < threshold)

            if is_boundary or is_last:
                chunks.append({
                    "chunk_id": f"semantic_{global_chunk_id}",
                    "source": doc["source"],
                    "section": "unknown",
                    "canon": "book_and_show",
                    "text": " ".join(current_sentences),
                    "strategy": "semantic"
                })
                current_sentences = []
                global_chunk_id += 1

    return chunks


def compare_chunking_strategies(documents: list[dict], embedding_layer=None) -> pd.DataFrame:
    strat_dict = {
        "fixed_45_no_overlap": fixed_word_chunking(documents, chunk_size=45, overlap=0),
        "fixed_45_overlap_15": fixed_word_chunking(documents, chunk_size=45, overlap=15),
        "structure_aware_recursive (FINAL)": build_final_chunks(documents, chunk_size=65, chunk_overlap=15),
    }

    children, parents = parent_child_chunking(documents)
    strat_dict["parent_child_children"] = children

    if embedding_layer:
        strat_dict["semantic_chunking"] = semantic_chunking(documents, embedding_layer, boundary_percentile=30)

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