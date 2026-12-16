# -*- coding: utf-8 -*-
import re


def count_words(text: str) -> int:
    return len(str(text).split())


def deduplicate(chunks: list[dict]) -> tuple[list[dict], list[str]]:
    seen, unique, removed = set(), [], []
    for c in chunks:
        key = (c.get("source", "unknown"), " ".join(c["text"].casefold().split()))
        if key in seen:
            removed.append(c["chunk_id"])
            continue
        seen.add(key)
        unique.append(c)
    return unique, removed


def format_one(chunk: dict, label: str) -> str:
    source = chunk.get("source", "unknown")
    section = chunk.get("section", "без раздела")
    return f"[{label}] ({source} — {section})\n{chunk['text']}"


def build_neighbor_index(all_chunks: list[dict]) -> dict:
    index = {}
    for c in all_chunks:
        if c.get("parent_id") is not None and c.get("part") is not None:
            index.setdefault((c["source"], c["parent_id"], int(c["part"])), c)
    return index


def add_neighbors(
    selected: list[dict],
    neighbor_index: dict,
    direction: str = "next",
    only_first: bool = False,
) -> list[dict]:
    result, known = [], set()
    for pos, c in enumerate(selected):
        if c["chunk_id"] not in known:
            result.append(c)
            known.add(c["chunk_id"])

        if only_first and pos > 0:
            continue
        if c.get("parent_id") is None or c.get("part") is None:
            continue

        part = int(c["part"])
        if direction == "both":
            offsets = (-1, 1)
        elif direction == "next2":
            offsets = (1, 2)
        else:
            offsets = (1,)
        for offset in offsets:
            target = neighbor_index.get((c["source"], c["parent_id"], part + offset))
            if target and target["chunk_id"] not in known:
                result.append(target)
                known.add(target["chunk_id"])
    return result


def pack_context(chunks: list[dict], budget: int = 650, count_fn=count_words) -> dict:
    used, parts, selected, dropped, references = 0, [], [], [], {}
    for c in chunks:
        label = f"C{len(selected) + 1}"
        formatted = format_one(c, label)
        size = int(count_fn(formatted))
        if used + size > budget:
            dropped.append(c["chunk_id"])
            continue
        used += size
        selected.append(c)
        references[label] = c
        parts.append(formatted)
    return {
        "text": "\n\n".join(parts),
        "selected": selected,
        "dropped": dropped,
        "used": used,
        "budget": budget,
        "references": references,
    }


def make_context(
    candidates: list[dict],
    mode: str = "B",
    top_n: int = 3,
    budget: int = 650,
    count_fn=count_words,
    neighbors: dict | None = None,
) -> dict:
    if mode not in ("A", "B", "C", "C_bi", "C_next2"):
        raise ValueError("mode должен быть 'A', 'B', 'C', 'C_bi' или 'C_next2'")

    if mode == "A":
        chosen = candidates[:top_n]
        removed = []
    else:
        unique, removed = deduplicate(candidates)
        chosen = unique[:top_n]
        if mode == "C":
            if neighbors is None:
                raise ValueError("Для режима C передайте neighbors=build_neighbor_index(chunks)")
            chosen = add_neighbors(chosen, neighbors, direction="next", only_first=False)
        elif mode == "C_bi":
            if neighbors is None:
                raise ValueError("Для режима C_bi передайте neighbors=build_neighbor_index(chunks)")
            chosen = add_neighbors(chosen, neighbors, direction="both", only_first=True)
        elif mode == "C_next2":
            if neighbors is None:
                raise ValueError("Для режима C_next2 передайте neighbors=build_neighbor_index(chunks)")
            chosen = add_neighbors(chosen, neighbors, direction="next2", only_first=True)

    package = pack_context(chosen, budget=budget, count_fn=count_fn)
    package["removed_duplicates"] = removed
    package["mode"] = mode
    return package


def unknown_citations(answer: str, package: dict) -> list[str]:
    labels: set[str] = set()
    for bracket_group in re.findall(r"\[([^\[\]]+)\]", str(answer)):
        labels.update(re.findall(r"\b(C\d+)\b", bracket_group))
    return sorted(labels - set(package.get("references", {})))
