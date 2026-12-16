# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import requests
from bs4 import BeautifulSoup, Tag


DEFAULT_API_URL = "https://gameofthrones.fandom.com/ru/api.php"
USER_AGENT = "Mozilla/5.0 (compatible; ASOIAF-RAG-Parser/2.0)"
PROJECT_ROOT = Path(__file__).resolve().parent

SKIP_HEADINGS = {
    "примечания",
    "ссылки",
    "внешние ссылки",
    "см. также",
    "галерея",
    "появления",
    "источники",
    "навигация",
    "references",
    "external links",
    "gallery",
    "appearances",
    "see also",
}


def _clean_inline_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"\[\s*(?:\d+|[a-zа-я])\s*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[править[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([«(\[])\s+", r"\1", text)
    text = re.sub(r"\s+([»)\]])", r"\1", text)
    return text


def _extract_api_and_title(target: str) -> tuple[str, str]:
    target = target.strip()
    if target.startswith("http://") or target.startswith("https://"):
        parsed = urlparse(target)
        path = parsed.path
        if "/wiki/" in path:
            prefix, raw_title = path.split("/wiki/", 1)
            api_url = f"{parsed.scheme}://{parsed.netloc}{prefix}/api.php"
            title = unquote(raw_title).split("#")[0].replace("_", " ").strip()
            return api_url, title
        raise ValueError(f"Некорректная ссылка Fandom Wiki (ожидался путь /wiki/...): {target}")
    return DEFAULT_API_URL, target.replace("_", " ").strip()


def _resolve_title_via_opensearch(api_url: str, query: str, session: requests.Session) -> str:
    resp = session.get(
        api_url,
        params={"action": "opensearch", "search": query, "limit": 5, "format": "json"},
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()
    suggestions = payload[1] if len(payload) > 1 else []
    for item in suggestions:
        if "/" not in item:
            return item
    if suggestions:
        return suggestions[0]
    raise ValueError(f"Статья не найдена на Wiki по запросу: «{query}»")


def _extract_infobox_md(soup: BeautifulSoup) -> tuple[str, int]:
    infobox = soup.find("aside", class_="portable-infobox")
    if not infobox:
        return "", 0

    lines = []
    for item in infobox.find_all("div", class_="pi-data"):
        label_el = item.find(["h3", "div"], class_="pi-data-label")
        value_el = item.find("div", class_="pi-data-value")
        if not label_el or not value_el:
            continue

        for sup in value_el.find_all("sup"):
            sup.decompose()

        label = _clean_inline_text(label_el.get_text(" ", strip=True))
        if not label:
            continue

        li_items = value_el.find_all("li")
        if li_items:
            parts = [_clean_inline_text(li.get_text(" ", strip=True)) for li in li_items]
            value = "; ".join(p for p in parts if p)
        else:
            for br in value_el.find_all("br"):
                br.replace_with("; ")
            value = _clean_inline_text(value_el.get_text(" ", strip=True))
            value = re.sub(r"(?:;\s*){2,}", "; ", value).strip("; ")

        if value:
            lines.append(f"- **{label}:** {value}")

    if not lines:
        return "", 0
    return "## Краткая справка\n\n" + "\n".join(lines) + "\n\n", len(lines)


def _strip_junk(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(["aside", "figure", "figcaption", "script", "style", "noscript", "sup"]):
        tag.decompose()

    junk_classes = {
        "portable-infobox",
        "navbox",
        "toc",
        "wikia-gallery",
        "gallery",
        "thumb",
        "mw-editsection",
        "reference",
        "references",
        "noprint",
        "notice",
        "messagebox",
        "ambox",
        "quote-attribution-link",
        "article-media-placeholder",
    }
    for el in list(soup.find_all(True)):
        if not isinstance(el, Tag) or el.attrs is None:
            continue
        classes = set(el.get("class") or [])
        if classes & junk_classes:
            el.decompose()


def _parse_html_to_markdown(article_title: str, html: str) -> tuple[str, dict]:
    soup = BeautifulSoup(html, "html.parser")
    content_root = soup.find("div", class_="mw-parser-output") or soup

    infobox_md, infobox_fields = _extract_infobox_md(content_root)
    _strip_junk(content_root)

    blocks: list[tuple[str, str]] = []
    skip_section = False
    skip_level = 2
    list_items_count = 0

    for el in content_root.find_all(["h2", "h3", "h4", "p", "ul", "ol", "blockquote"]):
        if el.name in ("h2", "h3", "h4"):
            level = int(el.name[1])
            headline = el.find("span", class_="mw-headline")
            heading_text = _clean_inline_text((headline or el).get_text(" ", strip=True))
            if not heading_text:
                continue

            if heading_text.lower() in SKIP_HEADINGS:
                skip_section = True
                skip_level = level
                continue

            if skip_section and level <= skip_level:
                skip_section = False

            if not skip_section:
                blocks.append(("heading", f"{'#' * level} {heading_text}"))

        elif skip_section:
            continue

        elif el.name == "p":
            if el.find_parent(["li", "blockquote", "table"]):
                continue
            text = _clean_inline_text(el.get_text(" ", strip=True))
            if len(text) >= 15:
                blocks.append(("text", text))

        elif el.name in ("ul", "ol"):
            if el.find_parent(["ul", "ol", "table"]):
                continue
            items = []
            for li in el.find_all("li", recursive=False):
                item_text = _clean_inline_text(li.get_text(" ", strip=True))
                if item_text:
                    items.append(f"- {item_text}")
            if items:
                list_items_count += len(items)
                blocks.append(("list", "\n".join(items)))

        elif el.name == "blockquote":
            if el.find_parent(["blockquote", "table"]):
                continue
            quote_text = _clean_inline_text(el.get_text(" ", strip=True))
            if len(quote_text) >= 15:
                blocks.append(("quote", f"> {quote_text}"))

    cleaned_blocks: list[str] = []
    sections_count = 1 if infobox_fields > 0 else 0
    for idx, (kind, content) in enumerate(blocks):
        if kind == "heading":
            my_level = len(content.split(" ", 1)[0])
            has_body = False
            for nxt_kind, nxt_content in blocks[idx + 1:]:
                if nxt_kind == "heading":
                    nxt_level = len(nxt_content.split(" ", 1)[0])
                    if nxt_level <= my_level:
                        break
                else:
                    has_body = True
                    break
            if not has_body:
                continue
            sections_count += 1
        cleaned_blocks.append(content)

    parts = [f"# {article_title}\n\n"]
    if infobox_md:
        parts.append(infobox_md)
    if cleaned_blocks:
        parts.append("\n\n".join(cleaned_blocks) + "\n")

    md_text = "".join(parts)
    md_text = re.sub(r"\n{3,}", "\n\n", md_text).strip() + "\n"

    stats = {
        "words": len(md_text.split()),
        "sections": sections_count,
        "infobox_fields": infobox_fields,
        "list_items": list_items_count,
    }
    return md_text, stats


def parse_fandom_to_md(target: str, output_dir: str = "data") -> dict:
    api_url, title = _extract_api_and_title(target)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    resp = session.get(
        api_url,
        params={
            "action": "parse",
            "page": title,
            "prop": "text|displaytitle",
            "redirects": 1,
            "format": "json",
        },
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()

    if "error" in payload:
        resolved_title = _resolve_title_via_opensearch(api_url, title, session)
        resp = session.get(
            api_url,
            params={
                "action": "parse",
                "page": resolved_title,
                "prop": "text|displaytitle",
                "redirects": 1,
                "format": "json",
            },
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"Ошибка MediaWiki API: {payload['error'].get('info', payload['error'])}")

    parse_data = payload["parse"]
    article_title = parse_data["title"].strip()
    html = parse_data["text"]["*"]

    md_content, stats = _parse_html_to_markdown(article_title, html)

    safe_title = re.sub(r'[\\/*?:"<>|]', "", article_title).strip()
    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.mkdir(parents=True, exist_ok=True)
    filepath = out_path / f"{safe_title}.md"
    filepath.write_text(md_content, encoding="utf-8")

    base_wiki = api_url.replace("/api.php", "/wiki/")
    article_url = base_wiki + quote(article_title.replace(" ", "_"))

    result = {
        "title": article_title,
        "filepath": str(filepath),
        "url": article_url,
        **stats,
    }
    print(
        f"Сохранено: {filepath} | слов={stats['words']}, "
        f"разделов={stats['sections']}, инфобокс={stats['infobox_fields']}, списков={stats['list_items']}"
    )
    return result


def parse_many(targets: list[str], output_dir: str = "data", delay: float = 0.5) -> list[dict]:
    results = []
    for idx, target in enumerate(targets):
        try:
            res = parse_fandom_to_md(target, output_dir=output_dir)
            results.append(res)
        except Exception as exc:
            print(f"[Ошибка] {target}: {exc}")
        if idx + 1 < len(targets) and delay > 0:
            time.sleep(delay)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Парсер статей gameofthrones.fandom.com в чистый Markdown для RAG."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Названия статей или полные URL (например: 'Джон Сноу' 'Дейнерис Таргариен').",
    )
    parser.add_argument("-o", "--output", default="data", help="Папка сохранения (по умолчанию: data).")
    args = parser.parse_args()

    targets = args.targets or ["Джон Сноу"]
    parse_many(targets, output_dir=args.output)
