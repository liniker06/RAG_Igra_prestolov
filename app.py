# -*- coding: utf-8 -*-
from __future__ import annotations

import threading
import time
import tkinter as tk
import customtkinter as ctk

from ingestion import load_corpus
from chunking import build_final_chunks
from embeddings import EmbeddingLayer
from retrieval import LoreRetriever
from context_builder import build_neighbor_index, make_context, unknown_citations
from generation import active_backend, build_prompt, count_qwen_tokens, generate_answer
from wiki_parser import parse_fandom_to_md


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SAMPLE_QUESTIONS = [
    "Когда Арья впервые убила человека?",
    "Какая фамилия у Арьи и кто её родители?",
    "Чем закончилась Битва Бастардов?",
    "Какой курс биткоина в Староместе?",
]

SEARCH_METHODS = {
    "Hybrid + Rerank": ("hybrid", True),
    "Hybrid (RRF)": ("hybrid", False),
    "Dense (Qdrant)": ("dense", False),
    "BM25 (pymorphy3)": ("bm25", False),
}


class LoreMasterApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("🐉 Лор-мастер по вселенной «Игры Престолов» — RAG")
        self.geometry("1160x760")
        self.minsize(920, 620)

        self.pipeline: dict | None = None
        self.is_busy = True

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._start_init_pipeline()

    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_columnconfigure(0, weight=1)
        self.sidebar.grid_rowconfigure(12, weight=1)

        ctk.CTkLabel(
            self.sidebar,
            text="🐉 Лор-мастер",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, padx=18, pady=(18, 4), sticky="w")

        ctk.CTkLabel(
            self.sidebar,
            text="Локальный RAG по Вестеросу",
            font=ctk.CTkFont(size=12),
            text_color="#9AA4B2",
        ).grid(row=1, column=0, padx=18, pady=(0, 12), sticky="w")

        self.status_card = ctk.CTkFrame(self.sidebar, corner_radius=10, fg_color="#1D2430")
        self.status_card.grid(row=2, column=0, padx=14, pady=(0, 14), sticky="ew")
        self.status_card.grid_columnconfigure(0, weight=1)

        self.backend_label = ctk.CTkLabel(
            self.status_card,
            text=f"Генератор: {active_backend()}",
            font=ctk.CTkFont(size=12, weight="bold"),
            justify="left",
            wraplength=250,
        )
        self.backend_label.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self.corpus_label = ctk.CTkLabel(
            self.status_card,
            text="Корпус: загрузка...",
            font=ctk.CTkFont(size=12),
            text_color="#B8C2CC",
            justify="left",
        )
        self.corpus_label.grid(row=1, column=0, padx=12, pady=(0, 4), sticky="w")

        self.status_label = ctk.CTkLabel(
            self.status_card,
            text="● Инициализация индекса...",
            font=ctk.CTkFont(size=12),
            text_color="#F5B041",
            justify="left",
        )
        self.status_label.grid(row=2, column=0, padx=12, pady=(0, 10), sticky="w")

        ctk.CTkLabel(
            self.sidebar,
            text="Метод поиска",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=3, column=0, padx=16, pady=(4, 2), sticky="w")

        self.search_var = ctk.StringVar(value="Hybrid + Rerank")
        self.search_menu = ctk.CTkOptionMenu(
            self.sidebar,
            values=list(SEARCH_METHODS.keys()),
            variable=self.search_var,
        )
        self.search_menu.grid(row=4, column=0, padx=16, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(
            self.sidebar,
            text="Сборка контекста",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=5, column=0, padx=16, pady=(2, 2), sticky="w")

        self.context_var = ctk.StringVar(value="C_next2")
        self.context_menu = ctk.CTkOptionMenu(
            self.sidebar,
            values=["C_next2", "C_bi", "C", "B", "A"],
            variable=self.context_var,
        )
        self.context_menu.grid(row=6, column=0, padx=16, pady=(0, 10), sticky="ew")

        self.threshold_var = ctk.DoubleVar(value=0.845)
        self.threshold_label = ctk.CTkLabel(
            self.sidebar,
            text="Порог релевантности: 0.845",
            font=ctk.CTkFont(size=12),
        )
        self.threshold_label.grid(row=7, column=0, padx=16, pady=(2, 0), sticky="w")
        self.threshold_slider = ctk.CTkSlider(
            self.sidebar,
            from_=0.60,
            to=0.95,
            number_of_steps=70,
            variable=self.threshold_var,
            command=lambda v: self.threshold_label.configure(text=f"Порог релевантности: {v:.3f}"),
        )
        self.threshold_slider.grid(row=8, column=0, padx=16, pady=(2, 10), sticky="ew")

        self.budget_var = ctk.IntVar(value=750)
        self.budget_label = ctk.CTkLabel(
            self.sidebar,
            text="Бюджет контекста: 750 токенов",
            font=ctk.CTkFont(size=12),
        )
        self.budget_label.grid(row=9, column=0, padx=16, pady=(2, 0), sticky="w")
        self.budget_slider = ctk.CTkSlider(
            self.sidebar,
            from_=350,
            to=1200,
            number_of_steps=17,
            variable=self.budget_var,
            command=lambda v: self.budget_label.configure(text=f"Бюджет контекста: {int(round(v))} токенов"),
        )
        self.budget_slider.grid(row=10, column=0, padx=16, pady=(2, 14), sticky="ew")

        wiki_frame = ctk.CTkFrame(self.sidebar, corner_radius=10, fg_color="#1D2430")
        wiki_frame.grid(row=11, column=0, padx=14, pady=(0, 12), sticky="ew")
        wiki_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            wiki_frame,
            text="📥 Добавить статью с Wiki",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self.wiki_entry = ctk.CTkEntry(
            wiki_frame,
            placeholder_text="Название или URL (напр. Джон Сноу)",
        )
        self.wiki_entry.grid(row=1, column=0, padx=10, pady=(0, 8), sticky="ew")

        self.wiki_btn = ctk.CTkButton(
            wiki_frame,
            text="Спарсить и обновить базу",
            command=self._on_parse_wiki,
            state="disabled",
        )
        self.wiki_btn.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="ew")

        self.clear_btn = ctk.CTkButton(
            self.sidebar,
            text="Очистить историю чата",
            fg_color="#3A3F4B",
            hover_color="#4B5263",
            command=self._clear_chat,
        )
        self.clear_btn.grid(row=13, column=0, padx=16, pady=(6, 16), sticky="ew")

        self.main_area = ctk.CTkFrame(self, fg_color="transparent")
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=16, pady=14)
        self.main_area.grid_columnconfigure(0, weight=1)
        self.main_area.grid_rowconfigure(1, weight=1)

        examples_frame = ctk.CTkFrame(self.main_area, fg_color="transparent")
        examples_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        examples_frame.grid_columnconfigure((0, 1), weight=1)

        self.sample_buttons: list[ctk.CTkButton] = []
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            btn = ctk.CTkButton(
                examples_frame,
                text=sample,
                height=32,
                fg_color="#252C38",
                hover_color="#323C4D",
                anchor="w",
                font=ctk.CTkFont(size=12),
                state="disabled",
                command=lambda q=sample: self._submit_question(q),
            )
            btn.grid(row=idx // 2, column=idx % 2, padx=4, pady=3, sticky="ew")
            self.sample_buttons.append(btn)

        self.chat_scroll = ctk.CTkScrollableFrame(self.main_area, corner_radius=12)
        self.chat_scroll.grid(row=1, column=0, sticky="nsew")
        self.chat_scroll.grid_columnconfigure(0, weight=1)
        self._msg_row = 0

        self._add_system_banner(
            "Добро пожаловать в архивы Цитадели!\n"
            "Дождитесь окончания инициализации индекса слева, после чего задайте вопрос "
            "или выберите один из примеров выше."
        )

        input_frame = ctk.CTkFrame(self.main_area, fg_color="transparent")
        input_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        input_frame.grid_columnconfigure(0, weight=1)

        self.question_entry = ctk.CTkEntry(
            input_frame,
            height=44,
            font=ctk.CTkFont(size=14),
            placeholder_text="Задайте вопрос по вселенной «Игры Престолов»...",
            state="disabled",
        )
        self.question_entry.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.question_entry.bind("<Return>", lambda _event: self._on_send_clicked())

        self.send_btn = ctk.CTkButton(
            input_frame,
            text="Спросить",
            width=120,
            height=44,
            font=ctk.CTkFont(size=14, weight="bold"),
            state="disabled",
            command=self._on_send_clicked,
        )
        self.send_btn.grid(row=0, column=1)

    def _set_busy(self, busy: bool, status_text: str, color: str = "#F5B041"):
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        self.question_entry.configure(state=state)
        self.send_btn.configure(state=state)
        self.wiki_btn.configure(state=state)
        for btn in self.sample_buttons:
            btn.configure(state=state)
        self.status_label.configure(text=f"● {status_text}", text_color=color)

    def _scroll_to_bottom(self):
        self.update_idletasks()
        self.chat_scroll._parent_canvas.yview_moveto(1.0)

    def _add_system_banner(self, text: str):
        card = ctk.CTkFrame(self.chat_scroll, corner_radius=10, fg_color="#1D2430")
        card.grid(row=self._msg_row, column=0, padx=8, pady=6, sticky="ew")
        card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            card,
            text=text,
            font=ctk.CTkFont(size=13),
            text_color="#B8C2CC",
            justify="left",
            wraplength=760,
        ).grid(row=0, column=0, padx=14, pady=10, sticky="w")
        self._msg_row += 1
        self._scroll_to_bottom()

    def _add_user_message(self, text: str):
        card = ctk.CTkFrame(self.chat_scroll, corner_radius=12, fg_color="#1F4E79")
        card.grid(row=self._msg_row, column=0, padx=(100, 8), pady=6, sticky="e")
        ctk.CTkLabel(
            card,
            text=text,
            font=ctk.CTkFont(size=14),
            justify="left",
            wraplength=680,
        ).grid(row=0, column=0, padx=14, pady=10, sticky="w")
        self._msg_row += 1
        self._scroll_to_bottom()

    def _add_assistant_message(self, result: dict):
        card = ctk.CTkFrame(self.chat_scroll, corner_radius=12, fg_color="#232934")
        card.grid(row=self._msg_row, column=0, padx=(8, 40), pady=6, sticky="ew")
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card,
            text="🐉 Лор-мастер",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#7FB3D5",
        ).grid(row=0, column=0, padx=14, pady=(10, 4), sticky="w")

        answer_text = result["answer"]
        lines_est = sum(max(1, len(line) // 85 + 1) for line in answer_text.splitlines()) or 1
        box_height = min(320, max(44, lines_est * 22 + 12))

        textbox = ctk.CTkTextbox(
            card,
            height=box_height,
            fg_color="transparent",
            font=ctk.CTkFont(size=14),
            wrap="word",
            activate_scrollbars=(lines_est > 12),
        )
        textbox.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="ew")
        textbox.insert("1.0", answer_text)
        textbox.configure(state="disabled")

        footer = ctk.CTkFrame(card, fg_color="transparent")
        footer.grid(row=2, column=0, padx=14, pady=(0, 10), sticky="ew")
        footer.grid_columnconfigure(0, weight=1)

        if result.get("refused"):
            meta_str = f"Честный отказ по порогу релевантности • {result['elapsed']:.2f} с"
        else:
            meta_str = (
                f"Контекст: {result['used_tokens']}/{result['budget']} токенов • "
                f"Источников: {len(result['sources'])} • "
                f"Время: {result['elapsed']:.2f} с"
            )

        ctk.CTkLabel(
            footer,
            text=meta_str,
            font=ctk.CTkFont(size=11),
            text_color="#9AA4B2",
        ).grid(row=0, column=0, sticky="w")

        sources = result.get("sources", [])
        if sources:
            sources_box = ctk.CTkFrame(card, corner_radius=8, fg_color="#1A1F28")
            sources_box.grid_columnconfigure(0, weight=1)
            for idx, src in enumerate(sources):
                header_line = (
                    f"[{src['label']}] {src['chunk_id']} | {src['source']} | "
                    f"{src['section']} (score={src['score']:.3f})"
                )
                ctk.CTkLabel(
                    sources_box,
                    text=header_line,
                    font=ctk.CTkFont(size=11, weight="bold"),
                    text_color="#85C1E9",
                    justify="left",
                    wraplength=700,
                ).grid(row=idx * 2, column=0, padx=10, pady=(8 if idx == 0 else 6, 1), sticky="w")
                ctk.CTkLabel(
                    sources_box,
                    text=src["text"],
                    font=ctk.CTkFont(size=11),
                    text_color="#C5CDD6",
                    justify="left",
                    wraplength=700,
                ).grid(row=idx * 2 + 1, column=0, padx=10, pady=(0, 6), sticky="w")

            if result.get("bad_cites"):
                ctk.CTkLabel(
                    sources_box,
                    text=f"Предупреждение: несуществующие ссылки {result['bad_cites']}",
                    font=ctk.CTkFont(size=11),
                    text_color="#F5B041",
                ).grid(row=len(sources) * 2, column=0, padx=10, pady=(2, 8), sticky="w")

            is_open = {"v": False}

            def toggle_sources():
                if is_open["v"]:
                    sources_box.grid_forget()
                    toggle_btn.configure(text=f"Показать источники ({len(sources)})")
                    is_open["v"] = False
                else:
                    sources_box.grid(row=3, column=0, padx=14, pady=(0, 12), sticky="ew")
                    toggle_btn.configure(text="Скрыть источники")
                    is_open["v"] = True
                self._scroll_to_bottom()

            toggle_btn = ctk.CTkButton(
                footer,
                text=f"Показать источники ({len(sources)})",
                height=26,
                width=170,
                fg_color="#2D3646",
                hover_color="#3B475C",
                font=ctk.CTkFont(size=11),
                command=toggle_sources,
            )
            toggle_btn.grid(row=0, column=1, sticky="e")

        self._msg_row += 1
        self._scroll_to_bottom()

    def _clear_chat(self):
        for child in self.chat_scroll.winfo_children():
            child.destroy()
        self._msg_row = 0
        self._add_system_banner("История чата очищена. Задайте новый вопрос!")

    def _start_init_pipeline(self, notice: str | None = None):
        self._set_busy(True, "Загрузка индекса Qdrant...", "#F5B041")

        def worker():
            try:
                if self.pipeline is not None:
                    try:
                        self.pipeline["retriever"].close()
                    except Exception:
                        pass
                docs = load_corpus("data")
                chunks = build_final_chunks(docs, chunk_size=65, chunk_overlap=15)
                neighbor_index = build_neighbor_index(chunks)
                embedding_layer = EmbeddingLayer("multilingual-e5-small (Selected)")
                retriever = LoreRetriever(chunks, embedding_layer, storage_path="qdrant_storage")
                pipeline = {
                    "docs": docs,
                    "chunks": chunks,
                    "neighbor_index": neighbor_index,
                    "retriever": retriever,
                }
                self.after(0, lambda: self._on_pipeline_ready(pipeline, notice))
            except Exception as exc:
                self.after(0, lambda err=exc: self._on_pipeline_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_pipeline_ready(self, pipeline: dict, notice: str | None):
        self.pipeline = pipeline
        self.corpus_label.configure(
            text=f"Корпус: {len(pipeline['docs'])} файлов, {len(pipeline['chunks'])} чанков"
        )
        self.backend_label.configure(text=f"Генератор: {active_backend()}")
        self._set_busy(False, "Готов к работе", "#58D68D")
        if notice:
            self._add_system_banner(notice)
        self.question_entry.focus_set()

    def _on_pipeline_error(self, exc: Exception):
        self._set_busy(False, "Ошибка инициализации", "#EC7063")
        self._add_system_banner(f"Ошибка при запуске пайплайна: {exc}")

    def _on_send_clicked(self):
        question = self.question_entry.get().strip()
        if not question or self.is_busy:
            return
        self.question_entry.delete(0, tk.END)
        self._submit_question(question)

    def _submit_question(self, question: str):
        if self.is_busy or not self.pipeline:
            return
        self._add_user_message(question)
        self._set_busy(True, "Поиск и генерация ответа...", "#5DADE2")

        search_mode = self.search_var.get()
        context_mode = self.context_var.get()
        score_threshold = float(self.threshold_var.get())
        token_budget = int(round(self.budget_var.get()))

        def worker():
            t0 = time.perf_counter()
            try:
                method, use_rerank = SEARCH_METHODS[search_mode]
                retriever = self.pipeline["retriever"]
                neighbor_index = self.pipeline["neighbor_index"]

                results_df = retriever.retrieve(
                    question,
                    k=5,
                    method=method,
                    candidate_k=8,
                    score_threshold=score_threshold,
                    use_rerank=use_rerank,
                )

                if results_df.empty:
                    result = {
                        "answer": "В текущих хрониках нет информации по этому вопросу.",
                        "sources": [],
                        "used_tokens": 0,
                        "budget": token_budget,
                        "bad_cites": [],
                        "elapsed": time.perf_counter() - t0,
                        "refused": True,
                    }
                else:
                    candidates = results_df.to_dict(orient="records")
                    package = make_context(
                        candidates,
                        mode=context_mode,
                        top_n=3,
                        budget=token_budget,
                        count_fn=count_qwen_tokens,
                        neighbors=neighbor_index,
                    )
                    messages = build_prompt(question, package)
                    answer = generate_answer(messages, max_new_tokens=450)
                    bad_cites = unknown_citations(answer, package)
                    sources = [
                        {
                            "label": label,
                            "chunk_id": ch["chunk_id"],
                            "source": ch["source"],
                            "section": ch["section"],
                            "score": float(ch.get("reranker_score", ch.get("score", 0.0))),
                            "text": ch["text"],
                        }
                        for label, ch in package["references"].items()
                    ]
                    result = {
                        "answer": answer,
                        "sources": sources,
                        "used_tokens": package["used"],
                        "budget": package["budget"],
                        "bad_cites": bad_cites,
                        "elapsed": time.perf_counter() - t0,
                        "refused": False,
                    }
            except Exception as exc:
                result = {
                    "answer": f"[Ошибка при обработке вопроса]: {exc}",
                    "sources": [],
                    "used_tokens": 0,
                    "budget": token_budget,
                    "bad_cites": [],
                    "elapsed": time.perf_counter() - t0,
                    "refused": False,
                }

            self.after(0, lambda r=result: self._on_answer_ready(r))

        threading.Thread(target=worker, daemon=True).start()

    def _on_answer_ready(self, result: dict):
        self._add_assistant_message(result)
        self._set_busy(False, "Готов к работе", "#58D68D")
        self.question_entry.focus_set()

    def _on_parse_wiki(self):
        target = self.wiki_entry.get().strip()
        if not target or self.is_busy:
            return
        self._set_busy(True, f"Парсинг «{target}»...", "#F5B041")

        def worker():
            try:
                res = parse_fandom_to_md(target, output_dir="data")
                notice = (
                    f"Добавлена статья «{res['title']}» "
                    f"({res['words']} слов, {res['infobox_fields']} полей справки, "
                    f"{res['list_items']} пунктов списков). Индекс Qdrant обновлён!"
                )
                self.after(0, lambda: self.wiki_entry.delete(0, tk.END))
                self.after(0, lambda n=notice: self._start_init_pipeline(notice=n))
            except Exception as exc:
                self.after(0, lambda err=exc: self._on_wiki_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_wiki_error(self, exc: Exception):
        self._set_busy(False, "Готов к работе", "#58D68D")
        self._add_system_banner(f"Не удалось спарсить статью с Wiki: {exc}")

    def _on_close(self):
        if self.pipeline is not None:
            try:
                self.pipeline["retriever"].close()
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    app = LoreMasterApp()
    app.mainloop()
