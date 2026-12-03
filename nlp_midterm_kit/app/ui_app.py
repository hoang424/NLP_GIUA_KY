from __future__ import annotations

import io
import json
import os
import threading
import traceback
import uuid
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from .notebook_builder import CartItem, CellSpec, build_notebook_dict, format_preview_code, save_notebook
from .nlp_engine import (
    TaskResult,
    convert_text_to_label_studio_payload,
    inspect_label_studio_json,
    inspect_tabular_source,
    read_text_or_docx,
    run_classification,
    run_clustering_topic,
    run_med,
    run_ner_spacy,
    run_pos_tagging,
    run_semi_supervised,
    run_text_preprocess,
    run_turney_sopmi,
)


ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

FONT_FAMILY = "Segoe UI"
MONO_FONT = ("Consolas", 11)


class ResultViewer(ctk.CTkFrame):
    """Khung hien thi ket qua dung chung: Ket qua chu / Bieu do / Xem code Python."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.tabs = ctk.CTkTabview(self, anchor="nw")
        self.tabs.grid(row=0, column=0, sticky="nsew")
        self.tab_out = self.tabs.add("Kết quả")
        self.tab_img = self.tabs.add("Biểu đồ / Hình ảnh")
        self.tab_code = self.tabs.add("Xem code Python")

        for t in (self.tab_out, self.tab_img, self.tab_code):
            t.grid_rowconfigure(0, weight=1)
            t.grid_columnconfigure(0, weight=1)

        self.txt_out = ctk.CTkTextbox(self.tab_out, font=MONO_FONT, wrap="word")
        self.txt_out.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        self.img_scroll = ctk.CTkScrollableFrame(self.tab_img, fg_color="#FFFFFF")
        self.img_scroll.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.img_placeholder = ctk.CTkLabel(
            self.img_scroll,
            text="Chưa có biểu đồ hoặc WordCloud. Bấm 'Chạy phân tích' để xem.",
            font=(FONT_FAMILY, 12),
            text_color="#64748B",
        )
        self.img_placeholder.pack(pady=30)

        self.txt_code = ctk.CTkTextbox(self.tab_code, font=MONO_FONT, wrap="none")
        self.txt_code.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        self._kept_images: list[ctk.CTkImage] = []

    def show_result(self, res: TaskResult):
        self.txt_out.delete("1.0", "end")
        self.txt_out.insert("end", res.summary_text)

        # Render clean modular code preview with import & numbered section blocks
        self.txt_code.delete("1.0", "end")
        self.txt_code.insert("end", format_preview_code(res.imports, res.cells))

        # Render images
        for child in self.img_scroll.winfo_children():
            child.destroy()
        self._kept_images.clear()

        if res.preview_pngs:
            for png_bytes in res.preview_pngs:
                pil_img = Image.open(io.BytesIO(png_bytes))
                max_w = 780
                w, h = pil_img.size
                if w > max_w:
                    ratio = max_w / float(w)
                    disp_size = (max_w, max(1, int(h * ratio)))
                else:
                    disp_size = (w, h)
                c_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=disp_size)
                self._kept_images.append(c_img)
                lbl = ctk.CTkLabel(self.img_scroll, image=c_img, text="")
                lbl.pack(pady=8)
        else:
            ctk.CTkLabel(
                self.img_scroll,
                text="Tác vụ này không tạo biểu đồ.",
                font=(FONT_FAMILY, 12),
                text_color="#64748B",
            ).pack(pady=30)


class NLPHelperApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Trợ lý NLP — INF509076 (Offline)")
        self.geometry("1260x820")
        self.minsize(1080, 700)

        self.cart_items: list[CartItem] = []
        self.last_results: dict[str, TaskResult | None] = {}
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        self.pages: dict[str, ctk.CTkFrame] = {}
        self.active_page_key = ""

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        self._build_sidebar()
        self._build_main_area()
        self._select_page("preprocess")

        self.after(200, self._bring_to_front)

    def _bring_to_front(self):
        try:
            self.deiconify()
            self.state("normal")
            self.lift()
            self.attributes("-topmost", True)
            self.focus_force()
            self.after(500, lambda: self.attributes("-topmost", False))
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # SIDEBAR & LAYOUT
    # -------------------------------------------------------------------------
    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0, fg_color="#F1F5F9")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        title_lbl = ctk.CTkLabel(
            self.sidebar,
            text="Trợ lý NLP",
            font=(FONT_FAMILY, 22, "bold"),
            text_color="#0F172A",
        )
        title_lbl.pack(anchor="w", padx=20, pady=(20, 2))

        sub_lbl = ctk.CTkLabel(
            self.sidebar,
            text="INF509076 • Chạy 100% Offline",
            font=(FONT_FAMILY, 12),
            text_color="#475569",
        )
        sub_lbl.pack(anchor="w", padx=20, pady=(0, 18))

        nav_specs = [
            ("preprocess", "Đọc văn bản & WordCloud"),
            ("classify", "Phân loại văn bản"),
            ("sentiment", "Cảm xúc nâng cao"),
            ("cluster", "Gom nhóm chủ đề"),
            ("ner_med", "Thực thể NER, Từ loại & MED"),
            ("cart", "Giỏ bài nộp (0)"),
        ]

        for key, label in nav_specs:
            btn = ctk.CTkButton(
                self.sidebar,
                text=label,
                anchor="w",
                height=42,
                corner_radius=8,
                font=(FONT_FAMILY, 13, "bold" if key == "cart" else "normal"),
                fg_color="transparent",
                text_color="#1E293B",
                hover_color="#E2E8F0",
                command=lambda k=key: self._select_page(k),
            )
            btn.pack(fill="x", padx=14, pady=4)
            self.nav_buttons[key] = btn

        spacer = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        spacer.pack(fill="both", expand=True)

        self.toast_lbl = ctk.CTkLabel(
            self.sidebar,
            text="",
            font=(FONT_FAMILY, 11, "bold"),
            text_color="#047857",
            wraplength=215,
            justify="left",
        )
        self.toast_lbl.pack(anchor="w", padx=18, pady=(0, 8))

        status_box = ctk.CTkFrame(self.sidebar, fg_color="#E2E8F0", corner_radius=8)
        status_box.pack(fill="x", padx=14, pady=(0, 16))
        ctk.CTkLabel(
            status_box,
            text="● Không cần mạng • Không mở port",
            font=(FONT_FAMILY, 11),
            text_color="#0F766E",
        ).pack(padx=10, pady=8)

    def _build_main_area(self):
        self.content_holder = ctk.CTkFrame(self, fg_color="#FFFFFF", corner_radius=0)
        self.content_holder.grid(row=0, column=1, sticky="nsew")
        self.content_holder.grid_rowconfigure(0, weight=1)
        self.content_holder.grid_columnconfigure(0, weight=1)

        self.pages["preprocess"] = self._create_preprocess_page()
        self.pages["classify"] = self._create_classify_page()
        self.pages["sentiment"] = self._create_sentiment_page()
        self.pages["cluster"] = self._create_cluster_page()
        self.pages["ner_med"] = self._create_ner_med_page()
        self.pages["cart"] = self._create_cart_page()

        for p in self.pages.values():
            p.grid(row=0, column=0, sticky="nsew", padx=20, pady=16)
            p.grid_remove()

    def _select_page(self, key: str):
        if self.active_page_key and self.active_page_key in self.pages:
            self.pages[self.active_page_key].grid_remove()
        self.active_page_key = key
        self.pages[key].grid()

        for k, btn in self.nav_buttons.items():
            if k == key:
                btn.configure(fg_color="#2563EB", text_color="#FFFFFF", hover_color="#1D4ED8")
            else:
                btn.configure(
                    fg_color="#DCFCE7" if k == "cart" and self.cart_items else "transparent",
                    text_color="#065F46" if k == "cart" and self.cart_items else "#1E293B",
                    hover_color="#E2E8F0",
                )
        if key == "cart":
            self._refresh_cart_ui()

    def _show_toast(self, msg: str):
        self.toast_lbl.configure(text=msg)
        self.after(4000, lambda: self.toast_lbl.configure(text=""))

    def _update_cart_badge(self):
        cnt = len(self.cart_items)
        self.nav_buttons["cart"].configure(text=f"Giỏ bài nộp ({cnt})")
        if self.active_page_key != "cart":
            self.nav_buttons["cart"].configure(
                fg_color="#DCFCE7" if cnt > 0 else "transparent",
                text_color="#065F46" if cnt > 0 else "#1E293B",
            )

    def _run_async(self, run_btn: ctk.CTkButton, work_fn, on_success):
        orig_text = run_btn.cget("text")
        run_btn.configure(state="disabled", text="⏳ Đang xử lý...")

        def worker():
            try:
                res = work_fn()
                self.after(0, lambda: _done(res, None))
            except Exception as exc:
                err_msg = f"{exc}\n\n{traceback.format_exc()}"
                self.after(0, lambda: _done(None, err_msg))

        def _done(res, err):
            run_btn.configure(state="normal", text=orig_text)
            if err:
                messagebox.showerror("Có lỗi xảy ra", err.splitlines()[0] + "\n\nChi tiết:\n" + err[:800])
            else:
                on_success(res)

        threading.Thread(target=worker, daemon=True).start()

    def _add_to_cart(self, page_key: str):
        res = self.last_results.get(page_key)
        if not res:
            messagebox.showwarning("Chưa có kết quả", "Hãy bấm 'Chạy phân tích' trước khi thêm vào giỏ!")
            return
        idx = len(self.cart_items) + 1
        # Keep heading clean and natural
        clean_title = res.default_heading
        if clean_title.startswith("Câu "):
            parts = clean_title.split(":", 1)
            if len(parts) == 2:
                clean_title = f"Câu {idx}: {parts[1].strip()}"
        else:
            clean_title = f"Câu {idx}: {clean_title}"

        item = CartItem(
            id=str(uuid.uuid4())[:8],
            heading=clean_title,
            task_type=res.task_type,
            cells=[CellSpec(c.markdown, c.code, c.stdout, list(c.images_b64)) for c in res.cells],
            summary=f"{len(res.cells)} bước code",
            imports=list(res.imports),
        )
        self.cart_items.append(item)
        self._update_cart_badge()
        self._show_toast(f"✓ Đã thêm '{clean_title}' vào Giỏ bài nộp!")

    def _preview_dataframe_popup(self, df, title: str = "Xem trước dữ liệu"):
        if df is None or df.empty:
            messagebox.showinfo(title, "Không có dòng dữ liệu nào để hiển thị.")
            return
        win = ctk.CTkToplevel(self)
        win.title(title)
        win.geometry("820x460")
        win.grab_set()
        txt = ctk.CTkTextbox(win, font=MONO_FONT, wrap="none")
        txt.pack(fill="both", expand=True, padx=14, pady=14)
        txt.insert("end", df.head(20).to_string(index=False))

    def _export_df_dialog(self, res: TaskResult | None, default_name: str):
        if res is None or res.export_df is None or res.export_df.empty:
            messagebox.showwarning("Chưa có bảng kết quả", "Hãy chạy phân tích trước khi xuất Excel.")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")],
            initialfile=default_name,
        )
        if not p:
            return
        if p.lower().endswith(".csv"):
            res.export_df.to_csv(p, index=False, encoding="utf-8-sig")
        else:
            res.export_df.to_excel(p, index=False)
        messagebox.showinfo("Thành công", f"Đã lưu bảng kết quả tại:\n{p}")

    def _make_collapsible_section(self, parent, title: str = "⚙ Tùy chỉnh thêm") -> tuple[ctk.CTkButton, ctk.CTkFrame]:
        container = ctk.CTkFrame(parent, fg_color="transparent")
        body = ctk.CTkFrame(container, fg_color="#F8FAFC", corner_radius=8)
        state = {"open": False}

        def toggle():
            if state["open"]:
                body.pack_forget()
                btn.configure(text=f"▸ {title}")
                state["open"] = False
            else:
                body.pack(fill="x", pady=(4, 0))
                btn.configure(text=f"▾ {title}")
                state["open"] = True

        btn = ctk.CTkButton(
            container,
            text=f"▸ {title}",
            anchor="w",
            height=28,
            fg_color="transparent",
            text_color="#475569",
            hover_color="#F1F5F9",
            font=(FONT_FAMILY, 12, "bold"),
            command=toggle,
        )
        btn.pack(anchor="w")
        container._inner_body = body  # type: ignore[attr-defined]
        return container, body

    # -------------------------------------------------------------------------
    # PAGE 1: PREPROCESS, LAZY REGEX & WORDCLOUD
    # -------------------------------------------------------------------------
    def _create_preprocess_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self.content_holder, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(page, text="Đọc văn bản, Tìm câu theo mẫu & WordCloud", font=(FONT_FAMILY, 20, "bold"), text_color="#0F172A").grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Input box card
        card_in = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_in.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        card_in.grid_columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(card_in, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(hdr, text="Dán đoạn văn bản tiếng Việt hoặc mở file (.txt / .docx):", font=(FONT_FAMILY, 13, "bold")).pack(side="left")
        ctk.CTkButton(hdr, text="📂 Mở file .txt / .docx", width=150, height=30, command=self._p1_open_file).pack(side="right")

        self.p1_text = ctk.CTkTextbox(card_in, height=110, font=(FONT_FAMILY, 12), wrap="word")
        self.p1_text.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))
        self.p1_text.insert(
            "end",
            "Tiếng Việt, ngôn ngữ thiêng liêng của dân tộc Việt Nam, không chỉ là một phương tiện giao tiếp đơn thuần mà còn là biểu tượng văn hóa. "
            "Với hệ thống nguyên âm và phụ âm phong phú, tiếng Việt trở thành một kho tàng vô tận. "
            "Ngoài ra, tiếng Việt không chỉ là công cụ truyền đạt thông tin mà còn là ngôn ngữ của tình cảm và tư tưởng của người Việt Nam."
        )

        # Pattern bar
        card_pat = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_pat.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        card_pat.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(card_pat, text="Tìm câu chứa mẫu:", font=(FONT_FAMILY, 13, "bold")).grid(row=0, column=0, padx=12, pady=10, sticky="w")
        self.p1_pattern = tk.StringVar(value="tiếng việt ... là")
        ctk.CTkEntry(card_pat, textvariable=self.p1_pattern, height=34, font=(FONT_FAMILY, 13)).grid(row=0, column=1, padx=6, pady=10, sticky="ew")

        self.p1_lazy_mode = tk.BooleanVar(value=True)
        ctk.CTkSwitch(card_pat, text="Kiểu gõ nhanh (...)", variable=self.p1_lazy_mode, font=(FONT_FAMILY, 12)).grid(row=0, column=2, padx=12, pady=10)
        ctk.CTkLabel(
            card_pat,
            text="Mẹo: Gõ kiểu bình thường như 'tiếng việt ... là' — app tự chuyển thành Regex chuẩn (tắt công tắc nếu bạn muốn tự gõ Regex tay).",
            font=(FONT_FAMILY, 11),
            text_color="#64748B",
        ).grid(row=1, column=0, columnspan=3, padx=12, pady=(0, 8), sticky="w")

        # Collapsible advanced + action bar
        adv_wrap, adv_body = self._make_collapsible_section(page, "Tùy chỉnh thêm (tách từ, stopwords, lọc từ ghép, top từ WordCloud)")
        adv_wrap.grid(row=3, column=0, sticky="ew", pady=(0, 6))

        self.p1_pyvi = tk.BooleanVar(value=True)
        self.p1_lower = tk.BooleanVar(value=True)
        self.p1_stop = tk.BooleanVar(value=False)
        self.p1_compound = tk.BooleanVar(value=False)
        self.p1_topk = tk.StringVar(value="25")
        self.p1_minlen = tk.StringVar(value="1")

        ctk.CTkCheckBox(adv_body, text="Tách từ ghép tiếng Việt (PyVi)", variable=self.p1_pyvi).grid(row=0, column=0, padx=12, pady=8, sticky="w")
        ctk.CTkCheckBox(adv_body, text="Đưa về chữ thường", variable=self.p1_lower).grid(row=0, column=1, padx=12, pady=8, sticky="w")
        ctk.CTkCheckBox(adv_body, text="Bỏ từ nối (Stopwords)", variable=self.p1_stop).grid(row=0, column=2, padx=12, pady=8, sticky="w")
        ctk.CTkCheckBox(adv_body, text="Chỉ giữ từ ghép / tên riêng / viết tắt", variable=self.p1_compound).grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="w")

        f_nums = ctk.CTkFrame(adv_body, fg_color="transparent")
        f_nums.grid(row=1, column=2, padx=12, pady=(0, 8), sticky="w")
        ctk.CTkLabel(f_nums, text="Top từ WordCloud:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(f_nums, textvariable=self.p1_topk, width=55).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(f_nums, text="Độ dài từ >= ").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(f_nums, textvariable=self.p1_minlen, width=45).pack(side="left")

        # Action row
        act = ctk.CTkFrame(page, fg_color="transparent")
        act.grid(row=4, column=0, sticky="nsew")
        act.grid_rowconfigure(1, weight=1)
        act.grid_columnconfigure(0, weight=1)

        btn_bar = ctk.CTkFrame(act, fg_color="transparent")
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.p1_btn_run = ctk.CTkButton(btn_bar, text="▶ Chạy phân tích", height=38, width=160, font=(FONT_FAMILY, 13, "bold"), command=self._p1_run)
        self.p1_btn_run.pack(side="left", padx=(0, 8))
        self.p1_btn_cart = ctk.CTkButton(btn_bar, text="➕ Thêm vào Giỏ bài nộp", height=38, fg_color="#059669", hover_color="#047857", font=(FONT_FAMILY, 13, "bold"), state="disabled", command=lambda: self._add_to_cart("preprocess"))
        self.p1_btn_cart.pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_bar, text="🖼 Lưu ảnh WordCloud (.png)", height=38, fg_color="#475569", hover_color="#334155", command=self._p1_save_wc).pack(side="left")

        self.p1_viewer = ResultViewer(act)
        self.p1_viewer.grid(row=1, column=0, sticky="nsew")
        return page

    def _p1_open_file(self):
        p = filedialog.askopenfilename(filetypes=[("Văn bản / Word", "*.txt *.docx"), ("Tất cả", "*.*")])
        if p:
            txt = read_text_or_docx(p)
            self.p1_text.delete("1.0", "end")
            self.p1_text.insert("end", txt)

    def _p1_run(self):
        text = self.p1_text.get("1.0", "end").strip()
        pat = self.p1_pattern.get()
        lazy = self.p1_lazy_mode.get()
        pyvi_on = self.p1_pyvi.get()
        lower = self.p1_lower.get()
        stop = self.p1_stop.get()
        comp = self.p1_compound.get()
        try:
            topk = max(5, int(self.p1_topk.get()))
        except ValueError:
            topk = 25
        try:
            minlen = max(1, int(self.p1_minlen.get()))
        except ValueError:
            minlen = 1

        def work():
            return run_text_preprocess(
                text=text,
                pattern_raw=pat,
                use_lazy_pattern=lazy,
                use_pyvi=pyvi_on,
                lowercase=lower,
                remove_stopwords=stop,
                min_len=minlen,
                keep_compound_or_proper=comp,
                topk=topk,
            )

        def done(res: TaskResult):
            self.last_results["preprocess"] = res
            self.p1_viewer.show_result(res)
            self.p1_btn_cart.configure(state="normal")

        self._run_async(self.p1_btn_run, work, done)

    def _p1_save_wc(self):
        res = self.last_results.get("preprocess")
        if not res or not res.preview_pngs:
            messagebox.showwarning("Chưa có ảnh", "Hãy bấm 'Chạy phân tích' để tạo WordCloud trước.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")], initialfile="wordcloud.png")
        if p:
            with open(p, "wb") as f:
                f.write(res.preview_pngs[0])
            messagebox.showinfo("Thành công", f"Đã lưu ảnh WordCloud tại:\n{p}")

    # -------------------------------------------------------------------------
    # PAGE 2: TEXT CLASSIFICATION
    # -------------------------------------------------------------------------
    def _create_classify_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self.content_holder, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(page, text="Phân loại văn bản (Excel nhiều sheet / CSV / Nhiều file)", font=(FONT_FAMILY, 20, "bold"), text_color="#0F172A").grid(row=0, column=0, sticky="w", pady=(0, 8))

        card_f = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_f.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        card_f.grid_columnconfigure(1, weight=1)

        self.p2_paths: list[str] = []
        self.p2_mode = "multi_sheet"
        self.p2_preview_df = None

        ctk.CTkButton(card_f, text="📂 Chọn 1 hoặc nhiều file Excel/CSV", height=36, font=(FONT_FAMILY, 13, "bold"), command=self._p2_pick_files).grid(row=0, column=0, padx=12, pady=10, sticky="w")
        self.p2_file_lbl = ctk.CTkLabel(card_f, text="Chưa chọn file nào (hỗ trợ kiểu Poetry.xlsx nhiều sheet, file 1 bảng, hoặc chọn nhiều file G01..G11.xlsx)", font=(FONT_FAMILY, 12), text_color="#475569", anchor="w")
        self.p2_file_lbl.grid(row=0, column=1, padx=6, pady=10, sticky="ew")
        ctk.CTkButton(card_f, text="👁 Xem thử", width=95, height=32, fg_color="#475569", hover_color="#334155", command=lambda: self._preview_dataframe_popup(self.p2_preview_df)).grid(row=0, column=2, padx=12, pady=10)

        # Auto-detected dropdown row
        dd_row = ctk.CTkFrame(card_f, fg_color="transparent")
        dd_row.grid(row=1, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 10))

        self.p2_test_sheet_var = tk.StringVar(value="(Không có)")
        self.p2_text_col_var = tk.StringVar(value="")
        self.p2_label_col_var = tk.StringVar(value="")

        ctk.CTkLabel(dd_row, text="Sheet dùng để dự báo (Test):").pack(side="left", padx=(0, 4))
        self.p2_dd_sheet = ctk.CTkOptionMenu(dd_row, variable=self.p2_test_sheet_var, values=["(Không có)"], width=150)
        self.p2_dd_sheet.pack(side="left", padx=(0, 14))

        ctk.CTkLabel(dd_row, text="Cột nội dung:").pack(side="left", padx=(0, 4))
        self.p2_dd_tcol = ctk.CTkOptionMenu(dd_row, variable=self.p2_text_col_var, values=[""], width=140)
        self.p2_dd_tcol.pack(side="left", padx=(0, 14))

        ctk.CTkLabel(dd_row, text="Cột nhãn:").pack(side="left", padx=(0, 4))
        self.p2_dd_lcol = ctk.CTkOptionMenu(dd_row, variable=self.p2_label_col_var, values=[""], width=140)
        self.p2_dd_lcol.pack(side="left")

        # Main simple choices
        card_opt = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_opt.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        r0 = ctk.CTkFrame(card_opt, fg_color="transparent")
        r0.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(r0, text="Mô hình chạy:", font=(FONT_FAMILY, 13, "bold")).pack(side="left", padx=(0, 10))
        self.p2_m_nb = tk.BooleanVar(value=True)
        self.p2_m_knn = tk.BooleanVar(value=True)
        self.p2_m_lr = tk.BooleanVar(value=True)
        self.p2_m_svm = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(r0, text="Naïve Bayes", variable=self.p2_m_nb).pack(side="left", padx=8)
        ctk.CTkCheckBox(r0, text="KNN (Cosine)", variable=self.p2_m_knn).pack(side="left", padx=8)
        ctk.CTkCheckBox(r0, text="MaxEnt (Logistic)", variable=self.p2_m_lr).pack(side="left", padx=8)
        ctk.CTkCheckBox(r0, text="SVM", variable=self.p2_m_svm).pack(side="left", padx=8)

        r1 = ctk.CTkFrame(card_opt, fg_color="transparent")
        r1.pack(fill="x", padx=12, pady=(4, 10))
        self.p2_eval_var = tk.StringVar(value="kfold")
        self.p2_vec_var = tk.StringVar(value="tfidf")
        ctk.CTkLabel(r1, text="Cách chấm điểm:", font=(FONT_FAMILY, 13, "bold")).pack(side="left", padx=(0, 8))
        ctk.CTkRadioButton(r1, text="Kiểm định chéo (K-Fold)", variable=self.p2_eval_var, value="kfold").pack(side="left", padx=6)
        ctk.CTkRadioButton(r1, text="Chia 80% Train / 20% Test", variable=self.p2_eval_var, value="split").pack(side="left", padx=6)
        ctk.CTkLabel(r1, text="   |   Biểu diễn:", font=(FONT_FAMILY, 13, "bold")).pack(side="left", padx=(8, 8))
        ctk.CTkRadioButton(r1, text="TF-IDF", variable=self.p2_vec_var, value="tfidf").pack(side="left", padx=6)
        ctk.CTkRadioButton(r1, text="BoW (Đếm từ)", variable=self.p2_vec_var, value="bow").pack(side="left", padx=6)

        # Collapsible advanced
        adv_wrap, adv_body = self._make_collapsible_section(page, "Tùy chỉnh thêm (số fold K, KNN k, lọc từ giao, nhập câu test tay)")
        adv_wrap.grid(row=3, column=0, sticky="ew", pady=(0, 6))

        self.p2_pyvi = tk.BooleanVar(value=True)
        self.p2_intersect = tk.BooleanVar(value=False)
        self.p2_kfolds = tk.StringVar(value="5")
        self.p2_knnk = tk.StringVar(value="5")

        ar0 = ctk.CTkFrame(adv_body, fg_color="transparent")
        ar0.pack(fill="x", padx=12, pady=6)
        ctk.CTkCheckBox(ar0, text="Tách từ PyVi", variable=self.p2_pyvi).pack(side="left", padx=(0, 14))
        ctk.CTkCheckBox(ar0, text="Bỏ từ xuất hiện ở tất cả các lớp (set.intersection)", variable=self.p2_intersect).pack(side="left", padx=(0, 14))
        ctk.CTkLabel(ar0, text="Số K-Fold:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(ar0, textvariable=self.p2_kfolds, width=45).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(ar0, text="KNN k:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(ar0, textvariable=self.p2_knnk, width=45).pack(side="left")

        ctk.CTkLabel(adv_body, text="Thêm câu muốn dự đoán thử (mỗi dòng 1 câu, tùy chọn):", font=(FONT_FAMILY, 12)).pack(anchor="w", padx=12)
        self.p2_extra_test = ctk.CTkTextbox(adv_body, height=55, font=(FONT_FAMILY, 12))
        self.p2_extra_test.pack(fill="x", padx=12, pady=(2, 8))

        # Action + viewer
        act = ctk.CTkFrame(page, fg_color="transparent")
        act.grid(row=4, column=0, sticky="nsew")
        act.grid_rowconfigure(1, weight=1)
        act.grid_columnconfigure(0, weight=1)

        btn_bar = ctk.CTkFrame(act, fg_color="transparent")
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.p2_btn_run = ctk.CTkButton(btn_bar, text="▶ Chạy phân tích", height=38, width=160, font=(FONT_FAMILY, 13, "bold"), command=self._p2_run)
        self.p2_btn_run.pack(side="left", padx=(0, 8))
        self.p2_btn_cart = ctk.CTkButton(btn_bar, text="➕ Thêm vào Giỏ bài nộp", height=38, fg_color="#059669", hover_color="#047857", font=(FONT_FAMILY, 13, "bold"), state="disabled", command=lambda: self._add_to_cart("classify"))
        self.p2_btn_cart.pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_bar, text="📊 Xuất kết quả ra Excel", height=38, fg_color="#475569", hover_color="#334155", command=lambda: self._export_df_dialog(self.last_results.get("classify"), "ket_qua_phan_lop.xlsx")).pack(side="left")

        self.p2_viewer = ResultViewer(act)
        self.p2_viewer.grid(row=1, column=0, sticky="nsew")
        return page

    def _p2_pick_files(self):
        paths = filedialog.askopenfilenames(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("Tất cả", "*.*")])
        if not paths:
            return
        try:
            info = inspect_tabular_source(list(paths))
            self.p2_paths = info["paths"]
            self.p2_mode = info["kind"]
            self.p2_preview_df = info["preview_df"]
            self.p2_file_lbl.configure(text=info["summary"], text_color="#0F172A")

            sheets = ["(Không có)"] + info.get("sheets", [])
            self.p2_dd_sheet.configure(values=sheets)
            self.p2_test_sheet_var.set(info.get("guessed_test_sheet") or "(Không có)")

            cols = info.get("columns") or [""]
            self.p2_dd_tcol.configure(values=cols)
            self.p2_dd_lcol.configure(values=cols)
            self.p2_text_col_var.set(info.get("guessed_text_col") or cols[0])
            self.p2_label_col_var.set(info.get("guessed_label_col") or cols[-1])

            if self.p2_mode == "multi_sheet":
                self.p2_dd_sheet.configure(state="normal")
                self.p2_dd_tcol.configure(state="disabled")
                self.p2_dd_lcol.configure(state="disabled")
            elif self.p2_mode == "multi_file":
                self.p2_dd_sheet.configure(state="disabled")
                self.p2_dd_tcol.configure(state="normal")
                self.p2_dd_lcol.configure(state="disabled")
            else:
                self.p2_dd_sheet.configure(state="disabled")
                self.p2_dd_tcol.configure(state="normal")
                self.p2_dd_lcol.configure(state="normal")
        except Exception as exc:
            messagebox.showerror("Không đọc được file", str(exc))

    def _p2_run(self):
        if not self.p2_paths:
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file dữ liệu Excel hoặc CSV trước.")
            return
        models = []
        if self.p2_m_nb.get():
            models.append("NaiveBayes")
        if self.p2_m_knn.get():
            models.append("KNN")
        if self.p2_m_lr.get():
            models.append("MaxEnt")
        if self.p2_m_svm.get():
            models.append("SVM")
        if not models:
            messagebox.showwarning("Chưa chọn mô hình", "Hãy chọn ít nhất 1 mô hình.")
            return

        test_sheet = self.p2_test_sheet_var.get()
        if test_sheet == "(Không có)":
            test_sheet = ""
        try:
            kfolds = max(2, int(self.p2_kfolds.get()))
        except ValueError:
            kfolds = 5
        try:
            knnk = max(1, int(self.p2_knnk.get()))
        except ValueError:
            knnk = 5
        extra = [ln.strip() for ln in self.p2_extra_test.get("1.0", "end").splitlines() if ln.strip()]

        def work():
            return run_classification(
                file_paths=self.p2_paths,
                mode=self.p2_mode,
                test_sheet=test_sheet,
                text_col=self.p2_text_col_var.get(),
                label_col=self.p2_label_col_var.get(),
                vectorizer=self.p2_vec_var.get(),
                use_pyvi=self.p2_pyvi.get(),
                remove_intersect=self.p2_intersect.get(),
                selected_models=models,
                eval_mode=self.p2_eval_var.get(),
                k_folds=kfolds,
                knn_k=knnk,
                extra_test_texts=extra,
                use_relative_path=True,
            )

        def done(res: TaskResult):
            self.last_results["classify"] = res
            self.p2_viewer.show_result(res)
            self.p2_btn_cart.configure(state="normal")

        self._run_async(self.p2_btn_run, work, done)

    # -------------------------------------------------------------------------
    # PAGE 3: ADVANCED SENTIMENT (SEMI-SUPERVISED & TURNEY SO-PMI)
    # -------------------------------------------------------------------------
    def _create_sentiment_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self.content_holder, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(page, text="Phân tích cảm xúc nâng cao (Ít nhãn hoặc Không nhãn)", font=(FONT_FAMILY, 20, "bold"), text_color="#0F172A").grid(row=0, column=0, sticky="w", pady=(0, 8))

        card_in = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_in.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        card_in.grid_columnconfigure(1, weight=1)

        self.p3_path = ""
        self.p3_preview_df = None
        ctk.CTkButton(card_in, text="📂 Chọn file Excel/CSV", height=34, command=self._p3_pick_file).grid(row=0, column=0, padx=12, pady=8, sticky="w")
        self.p3_file_lbl = ctk.CTkLabel(card_in, text="Chưa chọn file (hoặc gõ bình luận trực tiếp vào ô bên dưới)", font=(FONT_FAMILY, 12), text_color="#475569", anchor="w")
        self.p3_file_lbl.grid(row=0, column=1, padx=6, pady=8, sticky="ew")
        ctk.CTkButton(card_in, text="Bỏ file", width=70, height=30, fg_color="#94A3B8", hover_color="#64748B", command=self._p3_clear_file).grid(row=0, column=2, padx=(4, 12), pady=8)

        dd_row = ctk.CTkFrame(card_in, fg_color="transparent")
        dd_row.grid(row=1, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 6))
        self.p3_tcol_var = tk.StringVar(value="comment")
        self.p3_lcol_var = tk.StringVar(value="label")
        ctk.CTkLabel(dd_row, text="Cột bình luận:").pack(side="left", padx=(0, 4))
        self.p3_dd_tcol = ctk.CTkOptionMenu(dd_row, variable=self.p3_tcol_var, values=["comment"], width=150)
        self.p3_dd_tcol.pack(side="left", padx=(0, 16))
        ctk.CTkLabel(dd_row, text="Cột nhãn (nếu chạy bán giám sát):").pack(side="left", padx=(0, 4))
        self.p3_dd_lcol = ctk.CTkOptionMenu(dd_row, variable=self.p3_lcol_var, values=["label"], width=150)
        self.p3_dd_lcol.pack(side="left")

        ctk.CTkLabel(card_in, text="Hoặc nhập nhanh bình luận (khi bán giám sát có thể ghi 'câu | pos' hoặc 'câu | neg'):", font=(FONT_FAMILY, 11), text_color="#64748B").grid(row=2, column=0, columnspan=3, padx=12, sticky="w")
        self.p3_manual = ctk.CTkTextbox(card_in, height=75, font=(FONT_FAMILY, 12))
        self.p3_manual.grid(row=3, column=0, columnspan=3, sticky="ew", padx=12, pady=(2, 10))
        self.p3_manual.insert(
            "end",
            "Sản phẩm rất tốt và hữu ích | pos\n"
            "Giao hàng quá tệ và rất xấu | neg\n"
            "Ứng dụng thông minh, dùng rất tuyệt vời\n"
            "Chất lượng kém, tôi cảm thấy lo ngại\n"
            "Thiết kế đẹp, trải nghiệm mượt mà\n"
            "Dịch vụ chậm chạp, quá thất vọng"
        )

        # Method switcher
        card_m = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_m.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        card_m.grid_columnconfigure(1, weight=1)

        r_mode = ctk.CTkFrame(card_m, fg_color="transparent")
        r_mode.grid(row=0, column=0, columnspan=3, sticky="ew", padx=12, pady=(10, 4))
        self.p3_method = tk.StringVar(value="turney")
        ctk.CTkLabel(r_mode, text="Cách làm:", font=(FONT_FAMILY, 13, "bold")).pack(side="left", padx=(0, 10))
        ctk.CTkRadioButton(r_mode, text="Turney SO-PMI (chỉ cần vài từ hạt giống)", variable=self.p3_method, value="turney").pack(side="left", padx=8)
        ctk.CTkRadioButton(r_mode, text="Bán giám sát (Self-Training)", variable=self.p3_method, value="self_training").pack(side="left", padx=8)
        ctk.CTkRadioButton(r_mode, text="Bán giám sát (Label Spreading)", variable=self.p3_method, value="label_spreading").pack(side="left", padx=8)

        self.p3_pos_seeds = tk.StringVar(value="tốt, hay, hữu ích, tuyệt vời, thông minh")
        self.p3_neg_seeds = tk.StringVar(value="xấu, tệ, nguy hiểm, lo ngại, thất vọng")
        ctk.CTkLabel(card_m, text="Từ hạt giống Tích cực:").grid(row=1, column=0, padx=(12, 4), pady=6, sticky="w")
        ctk.CTkEntry(card_m, textvariable=self.p3_pos_seeds, height=30).grid(row=1, column=1, padx=(0, 12), pady=6, sticky="ew")
        ctk.CTkLabel(card_m, text="Từ hạt giống Tiêu cực:").grid(row=2, column=0, padx=(12, 4), pady=(0, 10), sticky="w")
        ctk.CTkEntry(card_m, textvariable=self.p3_neg_seeds, height=30).grid(row=2, column=1, padx=(0, 12), pady=(0, 10), sticky="ew")

        # Action + viewer
        act = ctk.CTkFrame(page, fg_color="transparent")
        act.grid(row=3, column=0, sticky="nsew")
        act.grid_rowconfigure(1, weight=1)
        act.grid_columnconfigure(0, weight=1)

        btn_bar = ctk.CTkFrame(act, fg_color="transparent")
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.p3_btn_run = ctk.CTkButton(btn_bar, text="▶ Chạy phân tích", height=38, width=160, font=(FONT_FAMILY, 13, "bold"), command=self._p3_run)
        self.p3_btn_run.pack(side="left", padx=(0, 8))
        self.p3_btn_cart = ctk.CTkButton(btn_bar, text="➕ Thêm vào Giỏ bài nộp", height=38, fg_color="#059669", hover_color="#047857", font=(FONT_FAMILY, 13, "bold"), state="disabled", command=lambda: self._add_to_cart("sentiment"))
        self.p3_btn_cart.pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_bar, text="📊 Xuất kết quả ra Excel", height=38, fg_color="#475569", hover_color="#334155", command=lambda: self._export_df_dialog(self.last_results.get("sentiment"), "ket_qua_cam_xuc.xlsx")).pack(side="left")

        self.p3_viewer = ResultViewer(act)
        self.p3_viewer.grid(row=1, column=0, sticky="nsew")
        return page

    def _p3_pick_file(self):
        p = filedialog.askopenfilename(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("Tất cả", "*.*")])
        if not p:
            return
        try:
            info = inspect_tabular_source([p])
            self.p3_path = p
            self.p3_preview_df = info["preview_df"]
            self.p3_file_lbl.configure(text=info["summary"], text_color="#0F172A")
            cols = info["columns"] or ["comment"]
            self.p3_dd_tcol.configure(values=cols)
            self.p3_dd_lcol.configure(values=cols)
            self.p3_tcol_var.set(info.get("guessed_text_col") or cols[0])
            self.p3_lcol_var.set(info.get("guessed_label_col") or cols[-1])
        except Exception as exc:
            messagebox.showerror("Lỗi đọc file", str(exc))

    def _p3_clear_file(self):
        self.p3_path = ""
        self.p3_file_lbl.configure(text="Đã bỏ chọn file — đang dùng bình luận nhập ở ô bên dưới", text_color="#475569")

    def _p3_run(self):
        method = self.p3_method.get()
        fp = self.p3_path or None
        manual = self.p3_manual.get("1.0", "end")
        tcol = self.p3_tcol_var.get()
        lcol = self.p3_lcol_var.get()
        pos_s = self.p3_pos_seeds.get()
        neg_s = self.p3_neg_seeds.get()

        def work():
            if method == "turney":
                return run_turney_sopmi(fp, manual, text_col=tcol, pos_seeds_raw=pos_s, neg_seeds_raw=neg_s, use_relative_path=True)
            return run_semi_supervised(fp, manual, text_col=tcol, label_col=lcol, algo=method, use_relative_path=True)

        def done(res: TaskResult):
            self.last_results["sentiment"] = res
            self.p3_viewer.show_result(res)
            self.p3_btn_cart.configure(state="normal")

        self._run_async(self.p3_btn_run, work, done)

    # -------------------------------------------------------------------------
    # PAGE 4: CLUSTERING & TOPIC MODELING
    # -------------------------------------------------------------------------
    def _create_cluster_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self.content_holder, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(page, text="Gom nhóm văn bản & Trích xuất chủ đề (LSA / LDA + K-Means / K-Medoids)", font=(FONT_FAMILY, 20, "bold"), text_color="#0F172A").grid(row=0, column=0, sticky="w", pady=(0, 8))

        card_f = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_f.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        card_f.grid_columnconfigure(1, weight=1)

        self.p4_path = ""
        self.p4_preview_df = None
        ctk.CTkButton(card_f, text="📂 Chọn file Excel/CSV", height=36, font=(FONT_FAMILY, 13, "bold"), command=self._p4_pick_file).grid(row=0, column=0, padx=12, pady=10, sticky="w")
        self.p4_file_lbl = ctk.CTkLabel(card_f, text="Chưa chọn file dữ liệu văn bản", font=(FONT_FAMILY, 12), text_color="#475569", anchor="w")
        self.p4_file_lbl.grid(row=0, column=1, padx=6, pady=10, sticky="ew")
        ctk.CTkButton(card_f, text="👁 Xem thử", width=95, height=32, fg_color="#475569", hover_color="#334155", command=lambda: self._preview_dataframe_popup(self.p4_preview_df)).grid(row=0, column=2, padx=12, pady=10)

        dd_row = ctk.CTkFrame(card_f, fg_color="transparent")
        dd_row.grid(row=1, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 10))
        self.p4_tcol_var = tk.StringVar(value="content")
        self.p4_k_var = tk.StringVar(value="5")
        self.p4_topic_var = tk.StringVar(value="lsa")

        ctk.CTkLabel(dd_row, text="Cột văn bản:").pack(side="left", padx=(0, 4))
        self.p4_dd_tcol = ctk.CTkOptionMenu(dd_row, variable=self.p4_tcol_var, values=["content"], width=160)
        self.p4_dd_tcol.pack(side="left", padx=(0, 18))

        ctk.CTkLabel(dd_row, text="Số cụm / chủ đề (K):").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(dd_row, textvariable=self.p4_k_var, width=50).pack(side="left", padx=(0, 18))

        ctk.CTkLabel(dd_row, text="Trích chủ đề:").pack(side="left", padx=(0, 6))
        ctk.CTkRadioButton(dd_row, text="LSA (SVD)", variable=self.p4_topic_var, value="lsa").pack(side="left", padx=6)
        ctk.CTkRadioButton(dd_row, text="LDA", variable=self.p4_topic_var, value="lda").pack(side="left", padx=6)

        adv_wrap, adv_body = self._make_collapsible_section(page, "Tùy chỉnh thêm (Vectorizer, PyVi, Stopwords, số từ khóa đại diện)")
        adv_wrap.grid(row=2, column=0, sticky="ew", pady=(0, 6))

        self.p4_vec_var = tk.StringVar(value="tfidf")
        self.p4_pyvi = tk.BooleanVar(value=True)
        self.p4_stop = tk.BooleanVar(value=True)
        self.p4_topn = tk.StringVar(value="10")
        ar = ctk.CTkFrame(adv_body, fg_color="transparent")
        ar.pack(fill="x", padx=12, pady=8)
        ctk.CTkRadioButton(ar, text="TF-IDF", variable=self.p4_vec_var, value="tfidf").pack(side="left", padx=(0, 8))
        ctk.CTkRadioButton(ar, text="BoW (Count)", variable=self.p4_vec_var, value="bow").pack(side="left", padx=(0, 16))
        ctk.CTkCheckBox(ar, text="Tách từ PyVi", variable=self.p4_pyvi).pack(side="left", padx=(0, 12))
        ctk.CTkCheckBox(ar, text="Bỏ Stopwords", variable=self.p4_stop).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(ar, text="Top từ khóa:").pack(side="left", padx=(0, 4))
        ctk.CTkEntry(ar, textvariable=self.p4_topn, width=45).pack(side="left")

        act = ctk.CTkFrame(page, fg_color="transparent")
        act.grid(row=4, column=0, sticky="nsew")
        act.grid_rowconfigure(1, weight=1)
        act.grid_columnconfigure(0, weight=1)

        btn_bar = ctk.CTkFrame(act, fg_color="transparent")
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.p4_btn_run = ctk.CTkButton(btn_bar, text="▶ Chạy phân tích", height=38, width=160, font=(FONT_FAMILY, 13, "bold"), command=self._p4_run)
        self.p4_btn_run.pack(side="left", padx=(0, 8))
        self.p4_btn_cart = ctk.CTkButton(btn_bar, text="➕ Thêm vào Giỏ bài nộp", height=38, fg_color="#059669", hover_color="#047857", font=(FONT_FAMILY, 13, "bold"), state="disabled", command=lambda: self._add_to_cart("cluster"))
        self.p4_btn_cart.pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_bar, text="📊 Xuất nhãn cụm ra Excel", height=38, fg_color="#475569", hover_color="#334155", command=lambda: self._export_df_dialog(self.last_results.get("cluster"), "ket_qua_phan_cum.xlsx")).pack(side="left")

        self.p4_viewer = ResultViewer(act)
        self.p4_viewer.grid(row=1, column=0, sticky="nsew")
        return page

    def _p4_pick_file(self):
        p = filedialog.askopenfilename(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("Tất cả", "*.*")])
        if not p:
            return
        try:
            info = inspect_tabular_source([p])
            self.p4_path = p
            self.p4_preview_df = info["preview_df"]
            self.p4_file_lbl.configure(text=info["summary"], text_color="#0F172A")
            cols = info["columns"] or ["content"]
            self.p4_dd_tcol.configure(values=cols)
            self.p4_tcol_var.set(info.get("guessed_text_col") or cols[0])
        except Exception as exc:
            messagebox.showerror("Lỗi đọc file", str(exc))

    def _p4_run(self):
        if not self.p4_path:
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file Excel hoặc CSV cần gom nhóm.")
            return
        try:
            k_val = max(2, int(self.p4_k_var.get()))
        except ValueError:
            k_val = 5
        try:
            topn = max(3, int(self.p4_topn.get()))
        except ValueError:
            topn = 10

        def work():
            return run_clustering_topic(
                file_path=self.p4_path,
                text_col=self.p4_tcol_var.get(),
                k_clusters=k_val,
                topic_method=self.p4_topic_var.get(),
                vectorizer=self.p4_vec_var.get(),
                use_pyvi=self.p4_pyvi.get(),
                remove_stopwords=self.p4_stop.get(),
                top_words_n=topn,
                use_relative_path=True,
            )

        def done(res: TaskResult):
            self.last_results["cluster"] = res
            self.p4_viewer.show_result(res)
            self.p4_btn_cart.configure(state="normal")

        self._run_async(self.p4_btn_run, work, done)

    # -------------------------------------------------------------------------
    # PAGE 5: NER (SPACY / LABEL STUDIO), POS TAGGING & MED
    # -------------------------------------------------------------------------
    def _create_ner_med_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self.content_holder, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(page, text="Thực thể NER (spaCy), Gán nhãn Từ loại (POS) & Khoảng cách từ (MED)", font=(FONT_FAMILY, 20, "bold"), text_color="#0F172A").grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Sub-tabs inside Page 5 for clean separation
        sub_tabs = ctk.CTkTabview(page, anchor="nw", height=230)
        sub_tabs.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        t_ner = sub_tabs.add("Nhận diện thực thể (NER)")
        t_pos = sub_tabs.add("Gán nhãn từ loại (POS)")
        t_med = sub_tabs.add("Tính MED (Khoảng cách từ)")

        # --- Subtab NER ---
        t_ner.grid_columnconfigure(1, weight=1)
        self.p5_json_path = ""
        ctk.CTkButton(t_ner, text="📂 Chọn annotation.json", width=170, command=self._p5_pick_json).grid(row=0, column=0, padx=8, pady=6, sticky="w")
        self.p5_json_lbl = ctk.CTkLabel(t_ner, text="Chưa chọn file JSON xuất từ Label Studio", text_color="#475569", anchor="w")
        self.p5_json_lbl.grid(row=0, column=1, padx=6, pady=6, sticky="ew")
        ctk.CTkButton(t_ner, text="Tách .txt -> data.json (Label Studio)", width=230, fg_color="#475569", hover_color="#334155", command=self._p5_txt_to_ls).grid(row=0, column=2, padx=8, pady=6)

        f_ep = ctk.CTkFrame(t_ner, fg_color="transparent")
        f_ep.grid(row=1, column=0, columnspan=3, sticky="ew", padx=8, pady=2)
        self.p5_epochs = tk.StringVar(value="20")
        ctk.CTkLabel(f_ep, text="Câu cần test NER (có thể nhập nhiều dòng):").pack(side="left")
        ctk.CTkLabel(f_ep, text="Số vòng lặp (Epochs):").pack(side="right", padx=(10, 4))
        ctk.CTkEntry(f_ep, textvariable=self.p5_epochs, width=55).pack(side="right")

        self.p5_ner_test = ctk.CTkTextbox(t_ner, height=65, font=(FONT_FAMILY, 12))
        self.p5_ner_test.grid(row=2, column=0, columnspan=3, sticky="ew", padx=8, pady=4)
        self.p5_ner_test.insert("end", "Tôi đi học ở trường Đại học A tại thành phố B.\nCô ấy đi ngang con sông C.")

        self.p5_btn_ner = ctk.CTkButton(t_ner, text="▶ Huấn luyện & Test spaCy NER", height=34, font=(FONT_FAMILY, 13, "bold"), command=self._p5_run_ner)
        self.p5_btn_ner.grid(row=3, column=0, padx=8, pady=6, sticky="w")

        # --- Subtab POS ---
        t_pos.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(t_pos, text="Nhập câu tiếng Việt cần gán nhãn từ loại (Danh từ, Động từ, Tính từ...):").grid(row=0, column=0, padx=8, pady=(8, 4), sticky="w")
        self.p5_pos_text = ctk.CTkTextbox(t_pos, height=85, font=(FONT_FAMILY, 12))
        self.p5_pos_text.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        self.p5_pos_text.insert("end", "Sinh viên trường Đại học Kinh tế đang học môn Xử lý ngôn ngữ tự nhiên.")
        self.p5_btn_pos = ctk.CTkButton(t_pos, text="▶ Gán nhãn Từ loại (POS)", height=34, font=(FONT_FAMILY, 13, "bold"), command=self._p5_run_pos)
        self.p5_btn_pos.grid(row=2, column=0, padx=8, pady=8, sticky="w")

        # --- Subtab MED ---
        self.p5_s1 = tk.StringVar(value="intention")
        self.p5_s2 = tk.StringVar(value="execution")
        self.p5_subcost = tk.IntVar(value=1)
        ctk.CTkLabel(t_med, text="Từ gốc (X):").grid(row=0, column=0, padx=8, pady=10, sticky="w")
        ctk.CTkEntry(t_med, textvariable=self.p5_s1, width=200).grid(row=0, column=1, padx=6, pady=10)
        ctk.CTkLabel(t_med, text="Từ đích (Y):").grid(row=0, column=2, padx=8, pady=10, sticky="w")
        ctk.CTkEntry(t_med, textvariable=self.p5_s2, width=200).grid(row=0, column=3, padx=6, pady=10)

        ctk.CTkLabel(t_med, text="Chi phí Thay thế (Substitute):").grid(row=1, column=0, padx=8, pady=8, sticky="w")
        ctk.CTkRadioButton(t_med, text="1 (Levenshtein)", variable=self.p5_subcost, value=1).grid(row=1, column=1, padx=6, sticky="w")
        ctk.CTkRadioButton(t_med, text="2 (Jurafsky)", variable=self.p5_subcost, value=2).grid(row=1, column=2, padx=6, sticky="w")

        self.p5_btn_med = ctk.CTkButton(t_med, text="▶ Tính bảng quy hoạch động MED", height=34, font=(FONT_FAMILY, 13, "bold"), command=self._p5_run_med)
        self.p5_btn_med.grid(row=2, column=0, columnspan=2, padx=8, pady=10, sticky="w")

        # Bottom shared action + ResultViewer
        act = ctk.CTkFrame(page, fg_color="transparent")
        act.grid(row=2, column=0, sticky="nsew")
        act.grid_rowconfigure(1, weight=1)
        act.grid_columnconfigure(0, weight=1)

        btn_bar = ctk.CTkFrame(act, fg_color="transparent")
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.p5_btn_cart = ctk.CTkButton(btn_bar, text="➕ Thêm kết quả đang xem vào Giỏ bài nộp", height=36, fg_color="#059669", hover_color="#047857", font=(FONT_FAMILY, 13, "bold"), state="disabled", command=lambda: self._add_to_cart("ner_med"))
        self.p5_btn_cart.pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_bar, text="📊 Xuất bảng kết quả ra Excel", height=36, fg_color="#475569", hover_color="#334155", command=lambda: self._export_df_dialog(self.last_results.get("ner_med"), "ket_qua_ner_pos.xlsx")).pack(side="left")

        self.p5_viewer = ResultViewer(act)
        self.p5_viewer.grid(row=1, column=0, sticky="nsew")
        return page

    def _p5_pick_json(self):
        p = filedialog.askopenfilename(filetypes=[("JSON files", "*.json"), ("Tất cả", "*.*")])
        if not p:
            return
        try:
            info = inspect_label_studio_json(p)
            self.p5_json_path = p
            self.p5_json_lbl.configure(text=info["summary"], text_color="#0F172A")
        except Exception as exc:
            messagebox.showerror("Lỗi JSON", str(exc))

    def _p5_txt_to_ls(self):
        in_p = filedialog.askopenfilename(title="Chọn file .txt hoặc .docx", filetypes=[("Văn bản / Word", "*.txt *.docx"), ("Tất cả", "*.*")])
        if not in_p:
            return
        text = read_text_or_docx(in_p)
        payload = convert_text_to_label_studio_payload(text)
        out_p = filedialog.asksaveasfilename(defaultextension=".json", initialfile="data_label_studio.json", filetypes=[("JSON", "*.json")])
        if out_p:
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            messagebox.showinfo("Thành công", f"Đã tách {len(payload)} câu và lưu file chuẩn Label Studio tại:\n{out_p}")

    def _p5_run_ner(self):
        if not self.p5_json_path:
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file annotation.json xuất từ Label Studio.")
            return
        try:
            ep = max(5, int(self.p5_epochs.get()))
        except ValueError:
            ep = 20
        test_raw = self.p5_ner_test.get("1.0", "end")

        def work():
            return run_ner_spacy(self.p5_json_path, test_raw, epochs=ep, use_relative_path=True)

        def done(res: TaskResult):
            self.last_results["ner_med"] = res
            self.p5_viewer.show_result(res)
            self.p5_btn_cart.configure(state="normal")

        self._run_async(self.p5_btn_ner, work, done)

    def _p5_run_pos(self):
        txt = self.p5_pos_text.get("1.0", "end").strip()
        def work():
            return run_pos_tagging(txt)
        def done(res: TaskResult):
            self.last_results["ner_med"] = res
            self.p5_viewer.show_result(res)
            self.p5_btn_cart.configure(state="normal")
        self._run_async(self.p5_btn_pos, work, done)

    def _p5_run_med(self):
        s1 = self.p5_s1.get()
        s2 = self.p5_s2.get()
        sc = self.p5_subcost.get()
        def work():
            return run_med(s1, s2, sub_cost=sc)
        def done(res: TaskResult):
            self.last_results["ner_med"] = res
            self.p5_viewer.show_result(res)
            self.p5_btn_cart.configure(state="normal")
        self._run_async(self.p5_btn_med, work, done)

    # -------------------------------------------------------------------------
    # PAGE 6: SUBMISSION CART (.IPYNB BUILDER)
    # -------------------------------------------------------------------------
    def _create_cart_page(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self.content_holder, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(page, text="Giỏ bài nộp — Gộp thành 1 file .ipynb hoàn chỉnh", font=(FONT_FAMILY, 20, "bold"), text_color="#0F172A").grid(row=0, column=0, sticky="w", pady=(0, 8))

        # Student info card
        card_info = ctk.CTkFrame(page, fg_color="#F8FAFC", corner_radius=10)
        card_info.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        card_info.grid_columnconfigure(1, weight=1)
        card_info.grid_columnconfigure(3, weight=1)

        self.cart_name_var = tk.StringVar(value="")
        self.cart_mssv_var = tk.StringVar(value="")
        self.cart_title_var = tk.StringVar(value="Bài kiểm tra giữa kỳ - Xử lý ngôn ngữ tự nhiên")

        ctk.CTkLabel(card_info, text="Họ và tên:").grid(row=0, column=0, padx=(12, 6), pady=8, sticky="w")
        ctk.CTkEntry(card_info, textvariable=self.cart_name_var, placeholder_text="VD: Nguyễn Văn A").grid(row=0, column=1, padx=(0, 14), pady=8, sticky="ew")
        ctk.CTkLabel(card_info, text="MSSV:").grid(row=0, column=2, padx=(0, 6), pady=8, sticky="w")
        ctk.CTkEntry(card_info, textvariable=self.cart_mssv_var, placeholder_text="VD: 3123102xxxx").grid(row=0, column=3, padx=(0, 12), pady=8, sticky="ew")

        ctk.CTkLabel(card_info, text="Tiêu đề bài làm:").grid(row=1, column=0, padx=(12, 6), pady=(0, 10), sticky="w")
        ctk.CTkEntry(card_info, textvariable=self.cart_title_var).grid(row=1, column=1, columnspan=3, padx=(0, 12), pady=(0, 10), sticky="ew")

        # Scrollable cart list
        self.cart_list_frame = ctk.CTkScrollableFrame(page, fg_color="#F8FAFC", corner_radius=10)
        self.cart_list_frame.grid(row=2, column=0, sticky="nsew", pady=(0, 8))
        self.cart_list_frame.grid_columnconfigure(0, weight=1)

        # Bottom export bar
        bot = ctk.CTkFrame(page, fg_color="#F1F5F9", corner_radius=10)
        bot.grid(row=3, column=0, sticky="ew")

        self.cart_embed_outputs = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            bot,
            text="Nhúng sẵn kết quả chạy & hình ảnh (WordCloud, biểu đồ) vào trong file .ipynb",
            variable=self.cart_embed_outputs,
            font=(FONT_FAMILY, 12),
        ).pack(anchor="w", padx=14, pady=(10, 6))

        btn_row = ctk.CTkFrame(bot, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(0, 12))
        ctk.CTkButton(
            btn_row,
            text="💾 Xuất 1 file .ipynb hoàn chỉnh để nộp",
            height=42,
            fg_color="#059669",
            hover_color="#047857",
            font=(FONT_FAMILY, 14, "bold"),
            command=self._export_cart_ipynb,
        ).pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            btn_row,
            text="🗑 Xóa hết giỏ",
            height=42,
            fg_color="#DC2626",
            hover_color="#B91C1C",
            command=self._clear_cart,
        ).pack(side="right")

        return page

    def _refresh_cart_ui(self):
        for w in self.cart_list_frame.winfo_children():
            w.destroy()

        if not self.cart_items:
            ctk.CTkLabel(
                self.cart_list_frame,
                text="Giỏ bài nộp đang trống.\nHãy chạy phân tích ở các mục bên trái rồi bấm '➕ Thêm vào Giỏ bài nộp'.",
                font=(FONT_FAMILY, 13),
                text_color="#64748B",
                justify="center",
            ).pack(pady=50)
            return

        for idx, item in enumerate(self.cart_items):
            card = ctk.CTkFrame(self.cart_list_frame, fg_color="#FFFFFF", corner_radius=8, border_width=1, border_color="#E2E8F0")
            card.pack(fill="x", padx=8, pady=6)
            card.grid_columnconfigure(0, weight=1)

            title_var = tk.StringVar(value=item.heading)

            def on_title_change(*_, it=item, tv=title_var):
                it.heading = tv.get()

            title_var.trace_add("write", on_title_change)

            entry = ctk.CTkEntry(card, textvariable=title_var, font=(FONT_FAMILY, 13, "bold"), height=34)
            entry.grid(row=0, column=0, padx=10, pady=(10, 4), sticky="ew")

            img_cnt = sum(len(c.images_b64) for c in item.cells)
            info_txt = f"{len(item.cells)} cell code • {img_cnt} hình ảnh nhúng"
            ctk.CTkLabel(card, text=info_txt, font=(FONT_FAMILY, 11), text_color="#64748B").grid(row=1, column=0, padx=12, pady=(0, 8), sticky="w")

            acts = ctk.CTkFrame(card, fg_color="transparent")
            acts.grid(row=0, column=1, rowspan=2, padx=10, pady=8)

            ctk.CTkButton(acts, text="⬆", width=34, height=32, fg_color="#E2E8F0", text_color="#0F172A", hover_color="#CBD5E1", command=lambda i=idx: self._move_cart_item(i, -1)).pack(side="left", padx=2)
            ctk.CTkButton(acts, text="⬇", width=34, height=32, fg_color="#E2E8F0", text_color="#0F172A", hover_color="#CBD5E1", command=lambda i=idx: self._move_cart_item(i, 1)).pack(side="left", padx=2)
            ctk.CTkButton(acts, text="✏ Sửa code", width=95, height=32, command=lambda i=idx: self._edit_cart_item_code(i)).pack(side="left", padx=4)
            ctk.CTkButton(acts, text="🗑", width=36, height=32, fg_color="#FEE2E2", text_color="#B91C1C", hover_color="#FECACA", command=lambda i=idx: self._remove_cart_item(i)).pack(side="left", padx=2)

    def _move_cart_item(self, idx: int, delta: int):
        new_idx = idx + delta
        if 0 <= new_idx < len(self.cart_items):
            self.cart_items[idx], self.cart_items[new_idx] = self.cart_items[new_idx], self.cart_items[idx]
            self._refresh_cart_ui()

    def _remove_cart_item(self, idx: int):
        if 0 <= idx < len(self.cart_items):
            self.cart_items.pop(idx)
            self._update_cart_badge()
            self._refresh_cart_ui()

    def _clear_cart(self):
        if self.cart_items and messagebox.askyesno("Xác nhận", "Xóa toàn bộ các câu trong Giỏ bài nộp?"):
            self.cart_items.clear()
            self._update_cart_badge()
            self._refresh_cart_ui()

    def _edit_cart_item_code(self, idx: int):
        item = self.cart_items[idx]
        win = ctk.CTkToplevel(self)
        win.title(f"Chỉnh sửa code — {item.heading}")
        win.geometry("900x620")
        win.grab_set()

        scroll = ctk.CTkScrollableFrame(win, fg_color="#F8FAFC")
        scroll.pack(fill="both", expand=True, padx=12, pady=12)

        ctk.CTkLabel(scroll, text="Thư viện sử dụng cho câu này (tự động gộp lên đầu bài khi xuất):", font=(FONT_FAMILY, 13, "bold")).pack(anchor="w", padx=6, pady=(4, 2))
        imp_tb = ctk.CTkTextbox(scroll, height=95, font=MONO_FONT, wrap="none")
        imp_tb.pack(fill="x", padx=6, pady=(0, 10))
        imp_tb.insert("end", "\n".join(item.imports))

        boxes: list[tuple[CellSpec, ctk.CTkTextbox]] = []
        for ci, cell in enumerate(item.cells, 1):
            ctk.CTkLabel(scroll, text=f"Mục {idx + 1}.{ci}: {cell.markdown}", font=(FONT_FAMILY, 13, "bold")).pack(anchor="w", padx=6, pady=(8, 2))
            tb = ctk.CTkTextbox(scroll, height=180, font=MONO_FONT, wrap="none")
            tb.pack(fill="x", padx=6, pady=(0, 8))
            tb.insert("end", cell.code)
            boxes.append((cell, tb))

        def save_changes():
            item.imports = [ln.strip() for ln in imp_tb.get("1.0", "end").splitlines() if ln.strip()]
            for cell, tb in boxes:
                cell.code = tb.get("1.0", "end").rstrip() + "\n"
            win.destroy()
            self._show_toast("✓ Đã lưu chỉnh sửa code.")

        ctk.CTkButton(win, text="💾 Lưu thay đổi", height=38, fg_color="#059669", hover_color="#047857", font=(FONT_FAMILY, 13, "bold"), command=save_changes).pack(pady=(0, 12))

    def _export_cart_ipynb(self):
        if not self.cart_items:
            messagebox.showwarning("Giỏ trống", "Hãy thêm ít nhất 1 câu vào Giỏ bài nộp trước khi xuất!")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".ipynb",
            filetypes=[("Jupyter Notebook", "*.ipynb")],
            initialfile="Bai_Thi_NLP_Giua_Ky.ipynb",
        )
        if not p:
            return
        nb = build_notebook_dict(
            items=self.cart_items,
            student_name=self.cart_name_var.get(),
            student_id=self.cart_mssv_var.get(),
            doc_title=self.cart_title_var.get(),
            include_outputs=self.cart_embed_outputs.get(),
        )
        save_notebook(nb, p)
        messagebox.showinfo(
            "Xuất bài thành công",
            f"Đã xuất {len(self.cart_items)} câu vào 1 file duy nhất:\n{p}\n\n"
            "Lưu ý: Nếu chạy lại trên máy khác, hãy đặt file dữ liệu (Excel/CSV/JSON) cùng thư mục với file .ipynb này.",
        )
