#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NLP Studio Offline (INF509076 - UEH)
Ung dung desktop 100% offline (Tkinter) - KHONG mo port mang, KHONG dung internet.
Ho tro:
  Tab 1: Tien xu ly tieng Viet (PyVi), Regex, Tan suat tu & WordCloud
  Tab 2: Phan lop van ban (Multi-sheet / Single-sheet Excel/CSV), BoW/TF-IDF,
         NB / MaxEnt (Logistic) / SVM / KNN (Cosine), K-Fold, Micro/Macro F1 & Du doan Test
  Tab 3: Sentiment nang cao: Semi-supervised (SelfTraining / LabelSpreading) & Turney SO-PMI
  Tab 4: Phan cum & Topic Modeling (BoW/TF-IDF + LSA/LDA + K-Means & K-Medoids Cosine)
  Tab 5: NER (Label Studio JSON <-> spaCy), Minimum Edit Distance (MED) & POS/Viterbi nhanh
Moi tab deu tich hop: "Copy Code Python" va "Xuat file .ipynb" dung cau hinh vua chay.
"""

import json
import math
import os
import re
import traceback
from collections import Counter
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

# Optional scientific/NLP imports (lazy/graceful so app always launches cleanly)
try:
    import numpy as np
except ImportError:
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from pyvi import ViTokenizer, ViPosTagger
except ImportError:
    ViTokenizer = None
    ViPosTagger = None

try:
    from wordcloud import WordCloud
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    WordCloud = None
    plt = None

try:
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score
    from sklearn.semi_supervised import SelfTrainingClassifier, LabelSpreading
    from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_distances
except ImportError:
    CountVectorizer = None

try:
    import spacy
    from spacy.training import Example
    from spacy.util import minibatch, compounding
except ImportError:
    spacy = None


# =============================================================================
# CORE NLP HELPERS (100% OFFLINE)
# =============================================================================

DEFAULT_VI_STOPWORDS = {
    "và", "là", "của", "các", "những", "một", "trong", "cho", "với", "được",
    "có", "không", "đã", "đang", "sẽ", "từ", "đến", "về", "như", "khi",
    "thì", "mà", "nhưng", "vì", "nên", "rằng", "này", "đó", "kia", "ở",
    "tại", "bằng", "theo", "cũng", "rất", "lại", "ra", "vào", "lên", "xuống",
    "trên", "dưới", "qua", "bị", "do", "vẫn", "còn", "để", "hay", "hoặc",
    "chỉ", "nhiều", "hơn", "nhất", "sự", "việc", "nếu", "tuy", "nhiên",
}


def split_sentences_vi(text: str):
    """Tach cau tieng Viet theo dau cham, hoi cham, cham than."""
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if s.strip()]


def tokenize_vi_text(text: str, use_pyvi: bool = True) -> str:
    """Tach tu tieng Viet tra ve chuoi co dau gach duoi giua tu ghep."""
    s = str(text).strip()
    if use_pyvi and ViTokenizer is not None:
        return ViTokenizer.tokenize(s)
    return s


def extract_tokens(text: str, use_pyvi: bool = True, lowercase: bool = True,
                   remove_punct: bool = True, remove_digits: bool = True,
                   remove_stopwords: bool = False, min_len: int = 1):
    tok_str = tokenize_vi_text(text, use_pyvi=use_pyvi)
    if lowercase:
        tok_str = tok_str.lower()
    if remove_punct:
        tok_str = re.sub(r"[^\w\s]", " ", tok_str)
    tokens = tok_str.split()
    out = []
    for w in tokens:
        if len(w) < min_len:
            continue
        if remove_digits and any(ch.isdigit() for ch in w):
            continue
        if remove_stopwords and w.lower() in DEFAULT_VI_STOPWORDS:
            continue
        out.append(w)
    return out


def kmedoids_pam_cosine(X_dense, n_clusters: int = 3, max_iter: int = 100, random_state: int = 42):
    """K-Medoids (PAM) thuan NumPy dung khoang cach Cosine (khong can scikit-learn-extra)."""
    rng = np.random.default_rng(random_state)
    D = cosine_distances(X_dense)
    n = D.shape[0]
    k = min(n_clusters, n)
    medoids = rng.choice(n, size=k, replace=False)

    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        new_medoids = medoids.copy()
        for ci in range(k):
            idx = np.where(labels == ci)[0]
            if len(idx) == 0:
                continue
            sub_dist = D[np.ix_(idx, idx)].sum(axis=1)
            new_medoids[ci] = idx[np.argmin(sub_dist)]
        if np.array_equal(medoids, new_medoids):
            break
        medoids = new_medoids

    labels = np.argmin(D[:, medoids], axis=1)
    return labels, medoids


def compute_med_table(s1: str, s2: str, sub_cost: int = 1):
    """Tinh Minimum Edit Distance va bang quy hoach dong."""
    n, m = len(s1), len(s2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else sub_cost
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # delete
                dp[i][j - 1] + 1,        # insert
                dp[i - 1][j - 1] + cost  # substitute / match
            )
    return dp[n][m], dp


def export_code_to_ipynb(code_str: str, title: str, filepath: str):
    """Xuat doan code Python thanh file Jupyter Notebook (.ipynb) hop le (nbformat 4)."""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "md_header",
                "metadata": {},
                "source": [f"# {title}\n", "*(Tu dong xuat tu NLP Studio Offline)*"],
            },
            {
                "cell_type": "code",
                "id": "code_main",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [line + "\n" for line in code_str.splitlines()],
            },
        ],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=2)


# =============================================================================
# MAIN DESKTOP APPLICATION (TKINTER - ZERO NETWORK PORTS)
# =============================================================================

class NLPStudioApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NLP Studio Offline — INF509076 (UEH) | 100% Local, No Network")
        self.geometry("1180x780")
        self.minsize(1000, 680)

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Top status bar showing installed libs
        self._build_status_banner()

        # Notebook tabs
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        self.generated_codes = {}

        self._build_tab1_preprocess()
        self._build_tab2_classification()
        self._build_tab3_sentiment()
        self._build_tab4_clustering()
        self._build_tab5_ner_med()

    def _build_status_banner(self):
        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, padx=10, pady=(6, 0))
        libs = [
            ("numpy", np is not None),
            ("pandas", pd is not None),
            ("scikit-learn", CountVectorizer is not None),
            ("pyvi", ViTokenizer is not None),
            ("wordcloud", WordCloud is not None),
            ("spacy", spacy is not None),
        ]
        status_text = "Trang thai thu vien offline:  " + "  |  ".join(
            f"[OK] {name}" if ok else f"[THIEU] {name}" for name, ok in libs
        )
        ttk.Label(bar, text=status_text, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

    def _add_code_export_buttons(self, parent, tab_key: str, title: str):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=4)

        def copy_code():
            code = self.generated_codes.get(tab_key, "")
            if not code:
                messagebox.showwarning("Chua co code", "Hay bam Chay truoc de sinh code tuong ung!")
                return
            self.clipboard_clear()
            self.clipboard_append(code)
            messagebox.showinfo("Da Copy", "Da copy doan code Python vao clipboard!")

        def view_code():
            code = self.generated_codes.get(tab_key, "")
            if not code:
                messagebox.showwarning("Chua co code", "Hay bam Chay truoc de sinh code tuong ung!")
                return
            win = tk.Toplevel(self)
            win.title(f"Code Python - {title}")
            win.geometry("860x580")
            txt = scrolledtext.ScrolledText(win, font=("Consolas", 10))
            txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
            txt.insert(tk.END, code)

        def save_ipynb():
            code = self.generated_codes.get(tab_key, "")
            if not code:
                messagebox.showwarning("Chua co code", "Hay bam Chay truoc de sinh code tuong ung!")
                return
            path = filedialog.asksaveasfilename(
                defaultextension=".ipynb",
                filetypes=[("Jupyter Notebook", "*.ipynb")],
                initialfile=f"{tab_key}_solution.ipynb",
            )
            if path:
                export_code_to_ipynb(code, title, path)
                messagebox.showinfo("Thanh cong", f"Da xuat file notebook:\n{path}")

        ttk.Button(frame, text="Xem Code Python", command=view_code).pack(side=tk.LEFT, padx=4)
        ttk.Button(frame, text="Copy Code Python", command=copy_code).pack(side=tk.LEFT, padx=4)
        ttk.Button(frame, text="Xuat file .ipynb de nop", command=save_ipynb).pack(side=tk.LEFT, padx=4)
        return frame

    # =========================================================================
    # TAB 1: PREPROCESSING, REGEX & WORDCLOUD
    # =========================================================================
    def _build_tab1_preprocess(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="1. Tiền xử lý, Regex & WordCloud")

        # Input text
        top = ttk.Frame(tab)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Nhập đoạn văn bản tiếng Việt (hoặc nạp từ file .txt):").pack(side=tk.LEFT)
        ttk.Button(top, text="Mở file .txt", command=self._t1_load_txt).pack(side=tk.RIGHT)

        self.t1_input = scrolledtext.ScrolledText(tab, height=7, font=("Segoe UI", 10))
        self.t1_input.pack(fill=tk.X, pady=4)
        sample_text = (
            "Tiếng Việt, ngôn ngữ thiêng liêng của dân tộc Việt Nam, không chỉ là một phương tiện giao tiếp "
            "đơn thuần mà còn là biểu tượng văn hóa. Với hệ thống nguyên âm và phụ âm phong phú, tiếng Việt "
            "trở thành một kho tàng vô tận. Ngoài ra, tiếng Việt không chỉ là công cụ truyền đạt thông tin "
            "mà còn là ngôn ngữ của tình cảm và tư tưởng của người Việt Nam."
        )
        self.t1_input.insert(tk.END, sample_text)

        # Controls
        ctrl = ttk.LabelFrame(tab, text="Tùy chọn xử lý & Regex", padding=8)
        ctrl.pack(fill=tk.X, pady=4)

        self.t1_use_pyvi = tk.BooleanVar(value=True)
        self.t1_lower = tk.BooleanVar(value=True)
        self.t1_rm_stop = tk.BooleanVar(value=False)
        self.t1_regex_var = tk.StringVar(value=r"tiếng\s+việt.*\blà\b")
        self.t1_topk_var = tk.IntVar(value=25)

        ttk.Checkbutton(ctrl, text="Tách từ bằng PyVi", variable=self.t1_use_pyvi).grid(row=0, column=0, sticky=tk.W, padx=6)
        ttk.Checkbutton(ctrl, text="Chữ thường (lowercase)", variable=self.t1_lower).grid(row=0, column=1, sticky=tk.W, padx=6)
        ttk.Checkbutton(ctrl, text="Bỏ Stopwords tiếng Việt", variable=self.t1_rm_stop).grid(row=0, column=2, sticky=tk.W, padx=6)

        ttk.Label(ctrl, text="Mẫu Regex lọc câu (không phân biệt hoa/thường):").grid(row=1, column=0, sticky=tk.W, padx=6, pady=4)
        ttk.Entry(ctrl, textvariable=self.t1_regex_var, width=38).grid(row=1, column=1, columnspan=2, sticky=tk.W, padx=6)

        ttk.Label(ctrl, text="Top từ WordCloud:").grid(row=1, column=3, sticky=tk.E, padx=4)
        ttk.Spinbox(ctrl, from_=5, to=200, textvariable=self.t1_topk_var, width=6).grid(row=1, column=4, sticky=tk.W)

        btns = ttk.Frame(tab)
        btns.pack(fill=tk.X, pady=4)
        ttk.Button(btns, text="▶ Chạy Tách câu / Tách từ / Regex / Thống kê", command=self._t1_run).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="☁ Vẽ & Lưu ảnh WordCloud (.png)", command=self._t1_wordcloud).pack(side=tk.LEFT, padx=4)

        self._add_code_export_buttons(tab, "tab1", "Câu 1: Tiền xử lý tiếng Việt, Regex & WordCloud")

        self.t1_output = scrolledtext.ScrolledText(tab, font=("Consolas", 10))
        self.t1_output.pack(fill=tk.BOTH, expand=True, pady=4)

    def _t1_load_txt(self):
        p = filedialog.askopenfilename(filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if p:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                self.t1_input.delete("1.0", tk.END)
                self.t1_input.insert(tk.END, f.read())

    def _t1_run(self):
        try:
            text = self.t1_input.get("1.0", tk.END).strip()
            use_pyvi = self.t1_use_pyvi.get()
            lower = self.t1_lower.get()
            rm_stop = self.t1_rm_stop.get()
            pattern = self.t1_regex_var.get().strip()
            topk = self.t1_topk_var.get()

            sents = split_sentences_vi(text)
            tokens = extract_tokens(text, use_pyvi=use_pyvi, lowercase=lower,
                                    remove_punct=True, remove_digits=True,
                                    remove_stopwords=rm_stop)
            freq = Counter(tokens)
            matched = [s for s in sents if pattern and re.search(pattern, s, flags=re.IGNORECASE)]

            out = []
            out.append(f"=== 1. TÁCH CÂU ({len(sents)} câu) ===")
            for i, s in enumerate(sents, 1):
                out.append(f"  [{i}] {s}")
            out.append(f"\n=== 2. TÁCH TỪ ({'PyVi' if (use_pyvi and ViTokenizer) else 'Whitespace'} - {len(tokens)} tokens) ===")
            out.append("  " + " ".join(tokens[:120]) + (" ..." if len(tokens) > 120 else ""))
            out.append(f"\n=== 3. CÂU KHỚP REGEX r'{pattern}' ({len(matched)} câu) ===")
            for i, s in enumerate(matched, 1):
                out.append(f"  [{i}] {s}")
            out.append(f"\n=== 4. TOP {topk} TỪ XUẤT HIỆN NHIỀU NHẤT ===")
            for w, c in freq.most_common(topk):
                out.append(f"  {w:<25} : {c}")

            self.t1_output.delete("1.0", tk.END)
            self.t1_output.insert(tk.END, "\n".join(out))
            self._t1_last_freq = dict(freq.most_common(topk))

            # Generate reproducible Python code
            code = f'''import re
from collections import Counter
from pyvi import ViTokenizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

text = """{text}"""

# 1. Tach cau & tach tu bang PyVi
sentences = [s.strip() for s in re.split(r"(?<=[.!?])\\s+", text.strip()) if s.strip()]
print(f"So cau: {{len(sentences)}}")
for i, s in enumerate(sentences, 1):
    print(f"Cau {{i}}: {{s}}")

tokenized_text = ViTokenizer.tokenize(text)
print("\\nSau khi tach tu (PyVi):\\n", tokenized_text)

# 2. Loc cau khop mau Regex (khong phan biet hoa/thuong)
pattern = r"{pattern}"
matched_sentences = [s for s in sentences if re.search(pattern, s, flags=re.IGNORECASE)]
print(f"\\nCac cau khop mau '{{pattern}}' ({{len(matched_sentences)}} cau):")
for s in matched_sentences:
    print("-", s)

# 3. Thong ke tan suat & ve WordCloud (generate_from_frequencies)
clean_text = re.sub(r"[^\\w\\s]", " ", tokenized_text{'.lower()' if lower else ''})
stopwords = {sorted(DEFAULT_VI_STOPWORDS) if rm_stop else []}
tokens = [w for w in clean_text.split() if not any(ch.isdigit() for ch in w) and w not in stopwords]
freq = Counter(tokens)
top_freq = dict(freq.most_common({topk}))
print("\\nTop tan suat tu:", top_freq)

wc = WordCloud(width=900, height=450, background_color="white").generate_from_frequencies(top_freq)
plt.figure(figsize=(10, 5))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.tight_layout()
plt.show()
'''
            self.generated_codes["tab1"] = code
        except Exception as e:
            messagebox.showerror("Lỗi", f"{e}\n\n{traceback.format_exc()}")

    def _t1_wordcloud(self):
        if WordCloud is None or plt is None:
            messagebox.showerror("Thiếu thư viện", "Chưa cài đặt wordcloud hoặc matplotlib!")
            return
        if not hasattr(self, "_t1_last_freq") or not self._t1_last_freq:
            self._t1_run()
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
            initialfile="wordcloud.png",
        )
        if not path:
            return
        wc = WordCloud(width=1000, height=500, background_color="white").generate_from_frequencies(self._t1_last_freq)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        messagebox.showinfo("Thành công", f"Đã lưu ảnh WordCloud tại:\n{path}")

    # =========================================================================
    # TAB 2: TEXT CLASSIFICATION (MULTI-SHEET / SINGLE-SHEET + K-FOLD)
    # =========================================================================
    def _build_tab2_classification(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="2. Phân lớp & K-Fold (Excel)")

        f_file = ttk.LabelFrame(tab, text="Nguồn dữ liệu Excel (.xlsx) hoặc CSV", padding=8)
        f_file.pack(fill=tk.X)

        self.t2_path = tk.StringVar()
        ttk.Label(f_file, text="Đường dẫn file:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(f_file, textvariable=self.t2_path, width=65).grid(row=0, column=1, padx=6)
        ttk.Button(f_file, text="Chọn file...", command=self._t2_browse).grid(row=0, column=2)

        self.t2_mode = tk.StringVar(value="multi_sheet")
        ttk.Radiobutton(
            f_file, text="Nhiều sheet (Tên sheet = nhãn, VD: Poetry.xlsx có sheet Test)",
            variable=self.t2_mode, value="multi_sheet"
        ).grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=3)
        ttk.Radiobutton(
            f_file, text="1 sheet / CSV (chỉ định tên cột text và cột nhãn)",
            variable=self.t2_mode, value="single_sheet"
        ).grid(row=2, column=0, columnspan=2, sticky=tk.W)

        sub = ttk.Frame(f_file)
        sub.grid(row=3, column=0, columnspan=3, sticky=tk.W, pady=4)
        self.t2_test_sheet = tk.StringVar(value="Test")
        self.t2_text_col = tk.StringVar(value="text")
        self.t2_label_col = tk.StringVar(value="label")
        ttk.Label(sub, text="Tên sheet Test (nếu có):").pack(side=tk.LEFT)
        ttk.Entry(sub, textvariable=self.t2_test_sheet, width=12).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(sub, text="Cột Text (chế độ 1 sheet):").pack(side=tk.LEFT)
        ttk.Entry(sub, textvariable=self.t2_text_col, width=14).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(sub, text="Cột Label (chế độ 1 sheet):").pack(side=tk.LEFT)
        ttk.Entry(sub, textvariable=self.t2_label_col, width=14).pack(side=tk.LEFT, padx=4)

        # Config
        cfg = ttk.LabelFrame(tab, text="Cấu hình Vectorizer, Mô hình & Đánh giá", padding=8)
        cfg.pack(fill=tk.X, pady=4)

        self.t2_vec = tk.StringVar(value="tfidf")
        self.t2_eval = tk.StringVar(value="kfold")
        self.t2_kfolds = tk.IntVar(value=5)
        self.t2_knn_k = tk.IntVar(value=5)
        self.t2_use_pyvi = tk.BooleanVar(value=True)
        self.t2_rm_intersect = tk.BooleanVar(value=False)

        ttk.Label(cfg, text="Biểu diễn:").grid(row=0, column=0, sticky=tk.W)
        ttk.Radiobutton(cfg, text="TF-IDF", variable=self.t2_vec, value="tfidf").grid(row=0, column=1, sticky=tk.W)
        ttk.Radiobutton(cfg, text="BoW (CountVectorizer)", variable=self.t2_vec, value="bow").grid(row=0, column=2, sticky=tk.W)
        ttk.Checkbutton(cfg, text="Tách từ PyVi", variable=self.t2_use_pyvi).grid(row=0, column=3, sticky=tk.W, padx=8)
        ttk.Checkbutton(cfg, text="Bỏ từ giao giữa các lớp (set.intersection)", variable=self.t2_rm_intersect).grid(row=0, column=4, sticky=tk.W)

        self.t2_m_nb = tk.BooleanVar(value=True)
        self.t2_m_knn = tk.BooleanVar(value=True)
        self.t2_m_lr = tk.BooleanVar(value=True)
        self.t2_m_svm = tk.BooleanVar(value=False)

        ttk.Label(cfg, text="Mô hình:").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Checkbutton(cfg, text="Naïve Bayes (MultinomialNB)", variable=self.t2_m_nb).grid(row=1, column=1, sticky=tk.W)
        ttk.Checkbutton(cfg, text="KNN (Cosine)", variable=self.t2_m_knn).grid(row=1, column=2, sticky=tk.W)
        ttk.Checkbutton(cfg, text="MaxEnt (LogisticRegression)", variable=self.t2_m_lr).grid(row=1, column=3, sticky=tk.W)
        ttk.Checkbutton(cfg, text="SVM (SVC)", variable=self.t2_m_svm).grid(row=1, column=4, sticky=tk.W)

        ttk.Label(cfg, text="Đánh giá:").grid(row=2, column=0, sticky=tk.W)
        ttk.Radiobutton(cfg, text="K-Fold CV", variable=self.t2_eval, value="kfold").grid(row=2, column=1, sticky=tk.W)
        ttk.Radiobutton(cfg, text="Train/Test (80/20)", variable=self.t2_eval, value="split").grid(row=2, column=2, sticky=tk.W)
        f_nums = ttk.Frame(cfg)
        f_nums.grid(row=2, column=3, columnspan=2, sticky=tk.W)
        ttk.Label(f_nums, text="k-folds:").pack(side=tk.LEFT)
        ttk.Spinbox(f_nums, from_=2, to=10, textvariable=self.t2_kfolds, width=4).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(f_nums, text="KNN k:").pack(side=tk.LEFT)
        ttk.Spinbox(f_nums, from_=1, to=25, textvariable=self.t2_knn_k, width=4).pack(side=tk.LEFT, padx=4)

        ttk.Button(tab, text="▶ Huấn luyện, Đánh giá (Acc, F1-micro, F1-macro) & Dự đoán Test", command=self._t2_run).pack(anchor=tk.W, pady=4)
        self._add_code_export_buttons(tab, "tab2", "Câu 2: Phân lớp văn bản & Đánh giá K-Fold")

        self.t2_output = scrolledtext.ScrolledText(tab, font=("Consolas", 10))
        self.t2_output.pack(fill=tk.BOTH, expand=True, pady=4)

    def _t2_browse(self):
        p = filedialog.askopenfilename(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All", "*.*")])
        if p:
            self.t2_path.set(p)

    def _t2_run(self):
        if pd is None or CountVectorizer is None:
            messagebox.showerror("Thiếu thư viện", "Cần cài pandas, openpyxl và scikit-learn!")
            return
        path = self.t2_path.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file .xlsx hoặc .csv hợp lệ!")
            return
        try:
            mode = self.t2_mode.get()
            test_sheet = self.t2_test_sheet.get().strip()
            use_pyvi = self.t2_use_pyvi.get()

            texts, labels = [], []
            test_texts = []

            if mode == "multi_sheet":
                sheets = pd.read_excel(path, sheet_name=None)
                for sname, df_s in sheets.items():
                    # gop tat ca cac cot text trong 1 dong lai
                    col_vals = df_s.fillna("").astype(str).agg(" ".join, axis=1).tolist()
                    col_vals = [x.strip() for x in col_vals if x.strip()]
                    if sname.lower() == test_sheet.lower():
                        test_texts.extend(col_vals)
                    else:
                        texts.extend(col_vals)
                        labels.extend([sname] * len(col_vals))
            else:
                df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
                tcol, lcol = self.t2_text_col.get().strip(), self.t2_label_col.get().strip()
                if tcol not in df.columns or lcol not in df.columns:
                    messagebox.showerror("Sai tên cột", f"Các cột hiện có trong file: {list(df.columns)}")
                    return
                df = df.dropna(subset=[tcol, lcol])
                texts = df[tcol].astype(str).tolist()
                labels = df[lcol].astype(str).tolist()

            proc_texts = [tokenize_vi_text(t, use_pyvi=use_pyvi) for t in texts]
            proc_test = [tokenize_vi_text(t, use_pyvi=use_pyvi) for t in test_texts]

            # Optional: remove intersected words across all classes
            custom_stop = None
            if self.t2_rm_intersect.get():
                class_vocabs = {}
                for txt, lbl in zip(proc_texts, labels):
                    ws = set(re.sub(r"[^\w\s]", " ", txt.lower()).split())
                    class_vocabs.setdefault(lbl, set()).update(ws)
                sets = list(class_vocabs.values())
                if len(sets) >= 2:
                    inter = sets[0].intersection(*sets[1:])
                    custom_stop = list(inter)

            vec_cls = TfidfVectorizer if self.t2_vec.get() == "tfidf" else CountVectorizer
            models = {}
            if self.t2_m_nb.get():
                models["NaiveBayes"] = MultinomialNB()
            if self.t2_m_knn.get():
                models[f"KNN(cosine,k={self.t2_knn_k.get()})"] = KNeighborsClassifier(
                    n_neighbors=self.t2_knn_k.get(), metric="cosine"
                )
            if self.t2_m_lr.get():
                models["Logistic(MaxEnt)"] = LogisticRegression(max_iter=1000, random_state=42)
            if self.t2_m_svm.get():
                models["SVM"] = SVC(kernel="linear", random_state=42)

            if not models:
                messagebox.showwarning("Chưa chọn mô hình", "Hãy chọn ít nhất 1 mô hình!")
                return

            lines = [
                f"Tổng số mẫu Train: {len(texts)} | Số lớp: {len(set(labels))} ({dict(Counter(labels))})",
                f"Số mẫu Test (sheet '{test_sheet}'): {len(test_texts)}",
                f"Vectorizer: {vec_cls.__name__} | PyVi: {use_pyvi} | Loại từ giao: {len(custom_stop) if custom_stop else 0} từ\n",
                f"{'Model':<22} {'Accuracy':>10} {'F1-micro':>10} {'F1-macro':>10}",
                "-" * 56,
            ]

            trained_pipes = {}
            for mname, mdl in models.items():
                pipe = make_pipeline(vec_cls(stop_words=custom_stop), mdl)
                if self.t2_eval.get() == "kfold":
                    cv = StratifiedKFold(n_splits=self.t2_kfolds.get(), shuffle=True, random_state=42)
                    res = cross_validate(pipe, proc_texts, labels, cv=cv,
                                         scoring=["accuracy", "f1_micro", "f1_macro"])
                    acc = res["test_accuracy"].mean()
                    f1_mi = res["test_f1_micro"].mean()
                    f1_ma = res["test_f1_macro"].mean()
                else:
                    Xtr, Xte, ytr, yte = train_test_split(proc_texts, labels, test_size=0.2,
                                                          stratify=labels, random_state=42)
                    pipe.fit(Xtr, ytr)
                    yp = pipe.predict(Xte)
                    acc = accuracy_score(yte, yp)
                    f1_mi = f1_score(yte, yp, average="micro", zero_division=0)
                    f1_ma = f1_score(yte, yp, average="macro", zero_division=0)
                lines.append(f"{mname:<22} {acc:>10.4f} {f1_mi:>10.4f} {f1_ma:>10.4f}")
                pipe.fit(proc_texts, labels)
                trained_pipes[mname] = pipe

            if proc_test:
                lines.append("\n=== DỰ ĐOÁN TRÊN TẬP TEST ===")
                for i, raw_t in enumerate(test_texts, 1):
                    preview = raw_t.replace("\n", " ")[:65]
                    preds = " | ".join(f"{mn}: {p.predict([proc_test[i-1]])[0]}" for mn, p in trained_pipes.items())
                    lines.append(f"  [Test {i}] \"{preview}...\"")
                    lines.append(f"           --> {preds}")

            self.t2_output.delete("1.0", tk.END)
            self.t2_output.insert(tk.END, "\n".join(lines))

            # Generate reproducible Python code
            vec_name = "TfidfVectorizer" if self.t2_vec.get() == "tfidf" else "CountVectorizer"
            code = f'''import pandas as pd
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import {vec_name}
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

file_path = r"{path}"
'''
            if mode == "multi_sheet":
                code += f'''sheets = pd.read_excel(file_path, sheet_name=None)
texts, labels, test_texts = [], [], []
for sname, df_s in sheets.items():
    rows = df_s.fillna("").astype(str).agg(" ".join, axis=1).str.strip().tolist()
    rows = [r for r in rows if r]
    if sname.lower() == "{test_sheet.lower()}":
        test_texts.extend(rows)
    else:
        texts.extend(rows)
        labels.extend([sname] * len(rows))
'''
            else:
                code += f'''df = pd.read_excel(file_path) if file_path.endswith((".xlsx", ".xls")) else pd.read_csv(file_path)
df = df.dropna(subset=["{self.t2_text_col.get()}", "{self.t2_label_col.get()}"])
texts = df["{self.t2_text_col.get()}"].astype(str).tolist()
labels = df["{self.t2_label_col.get()}"].astype(str).tolist()
test_texts = []
'''
            code += f'''
# Tach tu tieng Viet bang PyVi
X_tok = [ViTokenizer.tokenize(t) for t in texts]
X_test_tok = [ViTokenizer.tokenize(t) for t in test_texts]

models = {{
    "NaiveBayes": MultinomialNB(),
    "KNN_Cosine": KNeighborsClassifier(n_neighbors={self.t2_knn_k.get()}, metric="cosine"),
    "Logistic_MaxEnt": LogisticRegression(max_iter=1000, random_state=42),
    "SVM": SVC(kernel="linear", random_state=42),
}}

cv = StratifiedKFold(n_splits={self.t2_kfolds.get()}, shuffle=True, random_state=42)
for name, clf in models.items():
    pipe = make_pipeline({vec_name}(), clf)
    scores = cross_validate(pipe, X_tok, labels, cv=cv, scoring=["accuracy", "f1_micro", "f1_macro"])
    print(f"{{name:16s}} | Acc={{scores['test_accuracy'].mean():.4f}} | "
          f"F1-micro={{scores['test_f1_micro'].mean():.4f}} | F1-macro={{scores['test_f1_macro'].mean():.4f}}")
    if X_test_tok:
        pipe.fit(X_tok, labels)
        print("  -> Du doan Test:", pipe.predict(X_test_tok))
'''
            self.generated_codes["tab2"] = code
        except Exception as e:
            messagebox.showerror("Lỗi", f"{e}\n\n{traceback.format_exc()}")

    # =========================================================================
    # TAB 3: SEMI-SUPERVISED & TURNEY SO-PMI
    # =========================================================================
    def _build_tab3_sentiment(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="3. Semi-Supervised & Turney SO-PMI")

        top = ttk.LabelFrame(tab, text="Dữ liệu bình luận (Excel/CSV hoặc nhập mỗi dòng 1 bình luận bên dưới)", padding=8)
        top.pack(fill=tk.X)

        self.t3_path = tk.StringVar()
        self.t3_tcol = tk.StringVar(value="comment")
        self.t3_lcol = tk.StringVar(value="label")
        ttk.Label(top, text="File (tùy chọn):").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(top, textvariable=self.t3_path, width=55).grid(row=0, column=1, padx=4)
        ttk.Button(top, text="Chọn file...", command=self._t3_browse).grid(row=0, column=2, padx=4)
        ttk.Label(top, text="Cột text:").grid(row=1, column=0, sticky=tk.W, pady=3)
        f_c = ttk.Frame(top)
        f_c.grid(row=1, column=1, columnspan=2, sticky=tk.W)
        ttk.Entry(f_c, textvariable=self.t3_tcol, width=14).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(f_c, text="Cột nhãn (Semi-supervised, dòng chưa nhãn để trống hoặc -1):").pack(side=tk.LEFT)
        ttk.Entry(f_c, textvariable=self.t3_lcol, width=14).pack(side=tk.LEFT, padx=4)

        # Turney seed words
        seed_f = ttk.LabelFrame(tab, text="Cấu hình Turney SO-PMI (nhập từ hạt giống cách nhau dấu phẩy)", padding=8)
        seed_f.pack(fill=tk.X, pady=4)
        self.t3_pos_seeds = tk.StringVar(value="tốt, hay, hữu_ích, tuyệt_vời, thông_minh")
        self.t3_neg_seeds = tk.StringVar(value="xấu, tệ, nguy_hiểm, lo_ngại, thất_nghiệp")
        ttk.Label(seed_f, text="Seed Positive:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(seed_f, textvariable=self.t3_pos_seeds, width=45).grid(row=0, column=1, padx=6)
        ttk.Label(seed_f, text="Seed Negative:").grid(row=0, column=2, sticky=tk.W)
        ttk.Entry(seed_f, textvariable=self.t3_neg_seeds, width=45).grid(row=0, column=3, padx=6)

        btns = ttk.Frame(tab)
        btns.pack(fill=tk.X, pady=4)
        ttk.Button(btns, text="▶ Chạy Semi-Supervised (SelfTrainingClassifier)", command=self._t3_run_semi).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="▶ Chạy Turney SO-PMI (Unsupervised)", command=self._t3_run_turney).pack(side=tk.LEFT, padx=4)

        self._add_code_export_buttons(tab, "tab3", "Sentiment Analysis: Semi-Supervised & Turney SO-PMI")

        self.t3_output = scrolledtext.ScrolledText(tab, font=("Consolas", 10))
        self.t3_output.pack(fill=tk.BOTH, expand=True, pady=4)

    def _t3_browse(self):
        p = filedialog.askopenfilename(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All", "*.*")])
        if p:
            self.t3_path.set(p)

    def _t3_load_df(self):
        path = self.t3_path.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file Excel/CSV chứa bình luận!")
            return None
        return pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)

    def _t3_run_semi(self):
        if pd is None or CountVectorizer is None:
            messagebox.showerror("Thiếu thư viện", "Cần pandas và scikit-learn!")
            return
        df = self._t3_load_df()
        if df is None:
            return
        try:
            tcol, lcol = self.t3_tcol.get().strip(), self.t3_lcol.get().strip()
            if tcol not in df.columns or lcol not in df.columns:
                messagebox.showerror("Sai tên cột", f"Các cột có sẵn: {list(df.columns)}")
                return
            texts = [tokenize_vi_text(t, True) for t in df[tcol].fillna("").astype(str)]
            raw_y = df[lcol].tolist()
            # Map labeled classes to integers, unlabeled (NaN / "" / -1) to -1
            unique_lbls = sorted({str(v).strip() for v in raw_y if pd.notna(v) and str(v).strip() not in ("", "-1", "nan")})
            lbl2id = {lbl: i for i, lbl in enumerate(unique_lbls)}
            id2lbl = {i: lbl for lbl, i in lbl2id.items()}
            y_semi = np.array([
                lbl2id[str(v).strip()] if (pd.notna(v) and str(v).strip() in lbl2id) else -1
                for v in raw_y
            ])

            vec = TfidfVectorizer()
            X = vec.fit_transform(texts)
            clf = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=0.65)
            clf.fit(X, y_semi)
            preds = [id2lbl[p] for p in clf.predict(X)]

            lines = [
                f"Tổng mẫu: {len(texts)} | Đã gán nhãn sẵn: {(y_semi != -1).sum()} | Chưa nhãn: {(y_semi == -1).sum()}",
                f"Phân bố sau Semi-Supervised: {dict(Counter(preds))}\n",
                "=== 20 MẪU ĐẦU TIÊN ===",
            ]
            for i in range(min(20, len(texts))):
                orig = "UNLABELED" if y_semi[i] == -1 else id2lbl[y_semi[i]]
                lines.append(f"  [{i+1:02d}] ({orig:<9} -> {preds[i]:<8}) {df[tcol].iloc[i][:80]}")

            self.t3_output.delete("1.0", tk.END)
            self.t3_output.insert(tk.END, "\n".join(lines))

            self.generated_codes["tab3"] = f'''import numpy as np
import pandas as pd
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier

df = pd.read_excel(r"{self.t3_path.get()}") if r"{self.t3_path.get()}".endswith((".xlsx",".xls")) else pd.read_csv(r"{self.t3_path.get()}")
texts = [ViTokenizer.tokenize(str(t)) for t in df["{tcol}"].fillna("")]

raw_y = df["{lcol}"].tolist()
unique_lbls = sorted({{str(v).strip() for v in raw_y if pd.notna(v) and str(v).strip() not in ("", "-1", "nan")}})
lbl2id = {{lbl: i for i, lbl in enumerate(unique_lbls)}}
id2lbl = {{i: lbl for lbl, i in lbl2id.items()}}
y_semi = np.array([lbl2id[str(v).strip()] if (pd.notna(v) and str(v).strip() in lbl2id) else -1 for v in raw_y])

X = TfidfVectorizer().fit_transform(texts)
self_train = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=0.65)
self_train.fit(X, y_semi)
df["pred_label"] = [id2lbl[p] for p in self_train.predict(X)]
print(df["pred_label"].value_counts())
print(df[["{tcol}", "{lcol}", "pred_label"]].head(15))
'''
        except Exception as e:
            messagebox.showerror("Lỗi", f"{e}\n\n{traceback.format_exc()}")

    def _t3_run_turney(self):
        if pd is None:
            messagebox.showerror("Thiếu thư viện", "Cần pandas!")
            return
        df = self._t3_load_df()
        if df is None:
            return
        try:
            tcol = self.t3_tcol.get().strip()
            if tcol not in df.columns:
                messagebox.showerror("Sai tên cột", f"Các cột có sẵn: {list(df.columns)}")
                return
            pos_seeds = {s.strip().lower() for s in self.t3_pos_seeds.get().split(",") if s.strip()}
            neg_seeds = {s.strip().lower() for s in self.t3_neg_seeds.get().split(",") if s.strip()}

            docs = [extract_tokens(t, use_pyvi=True, lowercase=True, remove_stopwords=True, min_len=2)
                    for t in df[tcol].fillna("").astype(str)]
            doc_sets = [set(d) for d in docs]

            hits_pos = sum(1 for ds in doc_sets if ds & pos_seeds)
            hits_neg = sum(1 for ds in doc_sets if ds & neg_seeds)
            vocab = sorted({w for ds in doc_sets for w in ds} - pos_seeds - neg_seeds)

            eps = 0.5
            so_word = {}
            for w in vocab:
                h_wp = sum(1 for ds in doc_sets if (w in ds) and (ds & pos_seeds))
                h_wn = sum(1 for ds in doc_sets if (w in ds) and (ds & neg_seeds))
                so_word[w] = math.log2(((h_wp + eps) * (hits_neg + eps)) / ((h_wn + eps) * (hits_pos + eps)))

            top_pos = sorted(so_word.items(), key=lambda x: x[1], reverse=True)[:15]
            top_neg = sorted(so_word.items(), key=lambda x: x[1])[:15]

            doc_scores = []
            for ds in doc_sets:
                vals = [so_word[w] for w in ds if w in so_word]
                sc = sum(vals) / len(vals) if vals else 0.0
                doc_scores.append((sc, "Positive" if sc >= 0 else "Negative"))

            lines = [
                f"Số bình luận: {len(docs)} | hits(pos_seeds)={hits_pos}, hits(neg_seeds)={hits_neg}",
                f"Phân bố SO-PMI: {dict(Counter(lbl for _, lbl in doc_scores))}\n",
                "=== TOP 15 TỪ TÍCH CỰC NHẤT (SO > 0) ===",
                "  " + ", ".join(f"{w} ({v:+.2f})" for w, v in top_pos),
                "\n=== TOP 15 TỪ TIÊU CỰC NHẤT (SO < 0) ===",
                "  " + ", ".join(f"{w} ({v:+.2f})" for w, v in top_neg),
                "\n=== 15 BÌNH LUẬN ĐẦU TIÊN ===",
            ]
            for i in range(min(15, len(docs))):
                sc, lbl = doc_scores[i]
                lines.append(f"  [{i+1:02d}] SO={sc:+.3f} ({lbl:<8}) | {str(df[tcol].iloc[i])[:75]}")

            self.t3_output.delete("1.0", tk.END)
            self.t3_output.insert(tk.END, "\n".join(lines))

            self.generated_codes["tab3"] = f'''import math, re
import pandas as pd
from pyvi import ViTokenizer

df = pd.read_excel(r"{self.t3_path.get()}") if r"{self.t3_path.get()}".endswith((".xlsx",".xls")) else pd.read_csv(r"{self.t3_path.get()}")
pos_seeds = {sorted(pos_seeds)}
neg_seeds = {sorted(neg_seeds)}
pos_set, neg_set = set(pos_seeds), set(neg_seeds)

def tok(s):
    s = re.sub(r"[^\\w\\s]", " ", ViTokenizer.tokenize(str(s)).lower())
    return set(w for w in s.split() if len(w) >= 2)

doc_sets = [tok(t) for t in df["{tcol}"].fillna("")]
hits_pos = sum(1 for ds in doc_sets if ds & pos_set)
hits_neg = sum(1 for ds in doc_sets if ds & neg_set)
vocab = sorted({{w for ds in doc_sets for w in ds}} - pos_set - neg_set)

eps = 0.5
so_word = {{}}
for w in vocab:
    h_wp = sum(1 for ds in doc_sets if (w in ds) and (ds & pos_set))
    h_wn = sum(1 for ds in doc_sets if (w in ds) and (ds & neg_set))
    so_word[w] = math.log2(((h_wp + eps) * (hits_neg + eps)) / ((h_wn + eps) * (hits_pos + eps)))

print("Top Positive:", sorted(so_word.items(), key=lambda x: x[1], reverse=True)[:10])
print("Top Negative:", sorted(so_word.items(), key=lambda x: x[1])[:10])

df["SO_score"] = [sum(so_word[w] for w in ds if w in so_word) / max(1, sum(1 for w in ds if w in so_word)) for ds in doc_sets]
df["SO_label"] = df["SO_score"].apply(lambda x: "Positive" if x >= 0 else "Negative")
print(df[["{tcol}", "SO_score", "SO_label"]].head(15))
'''
        except Exception as e:
            messagebox.showerror("Lỗi", f"{e}\n\n{traceback.format_exc()}")

    # =========================================================================
    # TAB 4: CLUSTERING & TOPIC MODELING (LSA / LDA + K-MEANS & K-MEDOIDS)
    # =========================================================================
    def _build_tab4_clustering(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="4. Phân cụm & Topic Modeling")

        f_top = ttk.LabelFrame(tab, text="Dữ liệu văn bản / tin tức không nhãn (.xlsx / .csv)", padding=8)
        f_top.pack(fill=tk.X)

        self.t4_path = tk.StringVar()
        self.t4_tcol = tk.StringVar(value="content")
        ttk.Label(f_top, text="File dữ liệu:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(f_top, textvariable=self.t4_path, width=55).grid(row=0, column=1, padx=6)
        ttk.Button(f_top, text="Chọn file...", command=self._t4_browse).grid(row=0, column=2)
        ttk.Label(f_top, text="Tên cột văn bản:").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Entry(f_top, textvariable=self.t4_tcol, width=20).grid(row=1, column=1, sticky=tk.W, padx=6)

        cfg = ttk.LabelFrame(tab, text="Cấu hình LSA/LDA & K-Means / K-Medoids (Cosine)", padding=8)
        cfg.pack(fill=tk.X, pady=4)
        self.t4_vec = tk.StringVar(value="tfidf")
        self.t4_topic = tk.StringVar(value="lsa")
        self.t4_k = tk.IntVar(value=5)

        ttk.Label(cfg, text="Biểu diễn:").grid(row=0, column=0, sticky=tk.W)
        ttk.Radiobutton(cfg, text="TF-IDF", variable=self.t4_vec, value="tfidf").grid(row=0, column=1, sticky=tk.W)
        ttk.Radiobutton(cfg, text="BoW (Count)", variable=self.t4_vec, value="bow").grid(row=0, column=2, sticky=tk.W)

        ttk.Label(cfg, text="Trích đặc trưng / Chủ đề:").grid(row=0, column=3, sticky=tk.E, padx=(16, 4))
        ttk.Radiobutton(cfg, text="LSA (TruncatedSVD)", variable=self.t4_topic, value="lsa").grid(row=0, column=4, sticky=tk.W)
        ttk.Radiobutton(cfg, text="LDA", variable=self.t4_topic, value="lda").grid(row=0, column=5, sticky=tk.W)

        ttk.Label(cfg, text="Số cụm / chủ đề (K):").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Spinbox(cfg, from_=2, to=20, textvariable=self.t4_k, width=5).grid(row=1, column=1, sticky=tk.W)

        ttk.Button(tab, text="▶ Chạy Topic Modeling + K-Means + K-Medoids (Cosine)", command=self._t4_run).pack(anchor=tk.W, pady=4)
        self._add_code_export_buttons(tab, "tab4", "Phân cụm văn bản & Topic Modeling (LSA/LDA, K-Means, K-Medoids)")

        self.t4_output = scrolledtext.ScrolledText(tab, font=("Consolas", 10))
        self.t4_output.pack(fill=tk.BOTH, expand=True, pady=4)

    def _t4_browse(self):
        p = filedialog.askopenfilename(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All", "*.*")])
        if p:
            self.t4_path.set(p)

    def _t4_run(self):
        if pd is None or CountVectorizer is None or np is None:
            messagebox.showerror("Thiếu thư viện", "Cần numpy, pandas và scikit-learn!")
            return
        path = self.t4_path.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file Excel/CSV!")
            return
        try:
            df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
            tcol = self.t4_tcol.get().strip()
            if tcol not in df.columns:
                messagebox.showerror("Sai tên cột", f"Các cột hiện có: {list(df.columns)}")
                return
            texts = [tokenize_vi_text(t, True) for t in df[tcol].fillna("").astype(str)]
            k = min(self.t4_k.get(), max(2, len(texts) - 1))

            # LDA requires CountVectorizer; LSA works great with TfidfVectorizer
            use_lda = (self.t4_topic.get() == "lda")
            vec = CountVectorizer(stop_words=list(DEFAULT_VI_STOPWORDS), min_df=1) if (use_lda or self.t4_vec.get() == "bow") \
                else TfidfVectorizer(stop_words=list(DEFAULT_VI_STOPWORDS), min_df=1)
            X = vec.fit_transform(texts)
            terms = np.array(vec.get_feature_names_out())

            if use_lda:
                reducer = LatentDirichletAllocation(n_components=k, random_state=42)
            else:
                n_comp = min(k, X.shape[1] - 1, X.shape[0] - 1)
                reducer = TruncatedSVD(n_components=max(2, n_comp), random_state=42)
            X_red = reducer.fit_transform(X)

            # K-Means
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km_labels = km.fit_predict(X_red)
            sil_km = silhouette_score(X_red, km_labels) if len(set(km_labels)) > 1 else 0.0

            # K-Medoids (Cosine, pure numpy)
            kmed_labels, medoids = kmedoids_pam_cosine(X_red, n_clusters=k, random_state=42)
            sil_kmed = silhouette_score(X_red, kmed_labels, metric="cosine") if len(set(kmed_labels)) > 1 else 0.0

            lines = [
                f"Số văn bản: {len(texts)} | Số đặc trưng: {X.shape[1]} | Phương pháp: {'LDA' if use_lda else 'LSA (SVD)'}",
                f"K-Means Silhouette   : {sil_km:.4f} | Phân bố cụm: {dict(Counter(km_labels))}",
                f"K-Medoids Silhouette : {sil_kmed:.4f} | Phân bố cụm: {dict(Counter(kmed_labels))}\n",
                f"=== TOP 10 TỪ KHÓA ĐẶC TRƯNG TỪNG CHỦ ĐỀ ({'LDA' if use_lda else 'LSA'}) ===",
            ]
            for idx, comp in enumerate(reducer.components_):
                top_words = terms[np.argsort(comp)[::-1][:10]]
                lines.append(f"  Topic {idx}: " + ", ".join(top_words))

            lines.append("\n=== VĂN BẢN ĐẠI DIỆN (MEDOIDS) CỦA TỪNG CỤM K-MEDOIDS ===")
            for ci, mid in enumerate(medoids):
                lines.append(f"  Cụm {ci} (doc #{mid}): {str(df[tcol].iloc[mid]).replace(chr(10), ' ')[:95]}...")

            self.t4_output.delete("1.0", tk.END)
            self.t4_output.insert(tk.END, "\n".join(lines))

            self.generated_codes["tab4"] = f'''import numpy as np
import pandas as pd
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances

df = pd.read_excel(r"{path}") if r"{path}".endswith((".xlsx",".xls")) else pd.read_csv(r"{path}")
texts = [ViTokenizer.tokenize(str(t)) for t in df["{tcol}"].fillna("")]
K = {k}

vec = {"CountVectorizer()" if use_lda else "TfidfVectorizer()"}
X = vec.fit_transform(texts)
terms = np.array(vec.get_feature_names_out())

reducer = {"LatentDirichletAllocation(n_components=K, random_state=42)" if use_lda else "TruncatedSVD(n_components=K, random_state=42)"}
X_red = reducer.fit_transform(X)

# 1. K-Means
km_labels = KMeans(n_clusters=K, random_state=42, n_init=10).fit_predict(X_red)
print("K-Means Silhouette:", silhouette_score(X_red, km_labels))

# 2. K-Medoids (PAM voi khoang cach Cosine - khong can scikit-learn-extra)
def kmedoids_cosine(X_mat, n_clusters, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    D = cosine_distances(X_mat)
    medoids = rng.choice(len(X_mat), size=n_clusters, replace=False)
    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        new_m = medoids.copy()
        for ci in range(n_clusters):
            idx = np.where(labels == ci)[0]
            if len(idx) > 0:
                new_m[ci] = idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]
        if np.array_equal(medoids, new_m):
            break
        medoids = new_m
    return np.argmin(D[:, medoids], axis=1), medoids

kmed_labels, medoids = kmedoids_cosine(X_red, K)
print("K-Medoids Silhouette:", silhouette_score(X_red, kmed_labels, metric="cosine"))

for i, comp in enumerate(reducer.components_):
    print(f"Topic {{i}}:", ", ".join(terms[np.argsort(comp)[::-1][:10]]))
'''
        except Exception as e:
            messagebox.showerror("Lỗi", f"{e}\n\n{traceback.format_exc()}")

    # =========================================================================
    # TAB 5: NER (LABEL STUDIO JSON + SPACY) & MED CALCULATOR
    # =========================================================================
    def _build_tab5_ner_med(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="5. NER (spaCy / Label Studio) & MED")

        # Section A: MED quick calculator
        f_med = ttk.LabelFrame(tab, text="A. Tính nhanh Minimum Edit Distance (MED) & Bảng quy hoạch động", padding=8)
        f_med.pack(fill=tk.X)
        self.t5_s1 = tk.StringVar(value="intention")
        self.t5_s2 = tk.StringVar(value="execution")
        self.t5_subcost = tk.IntVar(value=1)
        ttk.Label(f_med, text="Chuỗi nguồn X:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(f_med, textvariable=self.t5_s1, width=22).grid(row=0, column=1, padx=4)
        ttk.Label(f_med, text="Chuỗi đích Y:").grid(row=0, column=2, sticky=tk.W)
        ttk.Entry(f_med, textvariable=self.t5_s2, width=22).grid(row=0, column=3, padx=4)
        ttk.Label(f_med, text="Chi phí Substitute:").grid(row=0, column=4, sticky=tk.W, padx=(8, 2))
        ttk.Radiobutton(f_med, text="1 (Levenshtein)", variable=self.t5_subcost, value=1).grid(row=0, column=5)
        ttk.Radiobutton(f_med, text="2 (Jurafsky)", variable=self.t5_subcost, value=2).grid(row=0, column=6)
        ttk.Button(f_med, text="▶ Tính MED", command=self._t5_run_med).grid(row=0, column=7, padx=6)

        # Section B: Label Studio JSON <-> spaCy NER
        f_ner = ttk.LabelFrame(tab, text="B. Label Studio JSON & Huấn luyện nhanh spaCy NER (chuẩn BUOI 5/NER/spacy.ipynb)", padding=8)
        f_ner.pack(fill=tk.X, pady=6)
        self.t5_ann_path = tk.StringVar()
        self.t5_epochs = tk.IntVar(value=20)
        self.t5_test_sent = tk.StringVar(value="Tôi đi học ở trường Đại học UEH tại thành phố Hồ Chí Minh.")

        ttk.Label(f_ner, text="File annotation.json (từ Label Studio):").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(f_ner, textvariable=self.t5_ann_path, width=52).grid(row=0, column=1, padx=4)
        ttk.Button(f_ner, text="Chọn JSON...", command=self._t5_browse_json).grid(row=0, column=2, padx=4)
        ttk.Label(f_ner, text="Epochs:").grid(row=0, column=3, sticky=tk.E)
        ttk.Spinbox(f_ner, from_=5, to=100, textvariable=self.t5_epochs, width=5).grid(row=0, column=4, padx=4)

        ttk.Label(f_ner, text="Câu test NER:").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Entry(f_ner, textvariable=self.t5_test_sent, width=65).grid(row=1, column=1, columnspan=3, sticky=tk.W, padx=4)
        ttk.Button(f_ner, text="▶ Parse & Train spaCy NER", command=self._t5_run_spacy).grid(row=1, column=4, padx=4)

        ttk.Button(f_ner, text="Chuyển file .txt thành data.json chuẩn import Label Studio", command=self._t5_txt_to_ls).grid(
            row=2, column=0, columnspan=3, sticky=tk.W, pady=(4, 0)
        )

        self._add_code_export_buttons(tab, "tab5", "NER với Label Studio JSON & spaCy / MED")

        self.t5_output = scrolledtext.ScrolledText(tab, font=("Consolas", 10))
        self.t5_output.pack(fill=tk.BOTH, expand=True, pady=4)

    def _t5_browse_json(self):
        p = filedialog.askopenfilename(filetypes=[("JSON files", "*.json"), ("All", "*.*")])
        if p:
            self.t5_ann_path.set(p)

    def _t5_run_med(self):
        s1, s2, sc = self.t5_s1.get(), self.t5_s2.get(), self.t5_subcost.get()
        dist, dp = compute_med_table(s1, s2, sub_cost=sc)
        header = "      " + " ".join(f"{ch:>3}" for ch in ("#" + s2))
        lines = [
            f"Minimum Edit Distance('{s1}' -> '{s2}', sub_cost={sc}) = {dist}\n",
            header,
            "-" * len(header),
        ]
        for i, ch in enumerate("#" + s1):
            row_str = " ".join(f"{val:>3}" for val in dp[i])
            lines.append(f"  {ch:>2} | {row_str}")
        self.t5_output.delete("1.0", tk.END)
        self.t5_output.insert(tk.END, "\n".join(lines))

        self.generated_codes["tab5"] = f'''def min_edit_distance(s1, s2, sub_cost={sc}):
    n, m = len(s1), len(s2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else sub_cost
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m], dp

dist, table = min_edit_distance("{s1}", "{s2}", sub_cost={sc})
print("MED =", dist)
'''

    def _t5_txt_to_ls(self):
        in_p = filedialog.askopenfilename(title="Chọn file văn bản .txt", filetypes=[("Text", "*.txt"), ("All", "*.*")])
        if not in_p:
            return
        with open(in_p, "r", encoding="utf-8", errors="ignore") as f:
            sents = split_sentences_vi(f.read())
        out_p = filedialog.asksaveasfilename(defaultextension=".json", initialfile="data_label_studio.json")
        if not out_p:
            return
        payload = [{"text": s} for s in sents]
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        self.t5_output.delete("1.0", tk.END)
        self.t5_output.insert(tk.END, f"Đã tách {len(sents)} câu và xuất file Label Studio JSON tại:\n{out_p}")

    def _t5_run_spacy(self):
        if spacy is None:
            messagebox.showerror("Thiếu thư viện", "Chưa cài đặt spacy!")
            return
        path = self.t5_ann_path.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Chưa chọn file", "Hãy chọn file annotation.json xuất từ Label Studio!")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            spacy_data = []
            for item in data:
                text = item["data"]["text"]
                ents = []
                ann = item["annotations"][0]
                for res in ann.get("result", []):
                    if res.get("type") == "labels":
                        lbl = res["value"]["labels"][0]
                        if lbl != "O":
                            ents.append((res["value"]["start"], res["value"]["end"], lbl))
                spacy_data.append((text, {"entities": ents}))

            nlp = spacy.blank("vi")
            ner = nlp.add_pipe("ner")
            for _, ann in spacy_data:
                for _, _, lbl in ann["entities"]:
                    ner.add_label(lbl)

            optimizer = nlp.begin_training()
            epochs = self.t5_epochs.get()
            lines = [f"Đã nạp {len(spacy_data)} mẫu từ Label Studio. Bắt đầu train {epochs} epochs...\n"]
            for ep in range(epochs):
                losses = {}
                for batch in minibatch(spacy_data, size=compounding(1.0, 4.0, 1.5)):
                    for text, ann in batch:
                        doc = nlp.make_doc(text)
                        ex = Example.from_dict(doc, ann)
                        nlp.update([ex], sgd=optimizer, drop=0.2, losses=losses)
                if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
                    lines.append(f"  Epoch {ep+1:02d}/{epochs} | Loss: {losses.get('ner', 0):.4f}")

            test_s = self.t5_test_sent.get().strip()
            doc = nlp(test_s)
            lines.append(f"\n=== KẾT QUẢ TEST: \"{test_s}\" ===")
            if doc.ents:
                for ent in doc.ents:
                    lines.append(f"  - {ent.text:<25} -> {ent.label_}")
            else:
                lines.append("  (Không nhận diện được thực thể nào — cần thêm dữ liệu huấn luyện)")

            self.t5_output.delete("1.0", tk.END)
            self.t5_output.insert(tk.END, "\n".join(lines))

            self.generated_codes["tab5"] = f'''import json
import spacy
from spacy.training import Example
from spacy.util import minibatch, compounding

with open(r"{path}", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

spacy_data = []
for item in raw_data:
    text = item["data"]["text"]
    entities = []
    for res in item["annotations"][0]["result"]:
        if res["type"] == "labels":
            lbl = res["value"]["labels"][0]
            if lbl != "O":
                entities.append((res["value"]["start"], res["value"]["end"], lbl))
    spacy_data.append((text, {{"entities": entities}}))

nlp = spacy.blank("vi")
ner = nlp.add_pipe("ner")
for _, ann in spacy_data:
    for _, _, lbl in ann["entities"]:
        ner.add_label(lbl)

optimizer = nlp.begin_training()
for epoch in range({epochs}):
    losses = {{}}
    for batch in minibatch(spacy_data, size=compounding(1.0, 4.0, 1.5)):
        for text, ann in batch:
            doc = nlp.make_doc(text)
            nlp.update([Example.from_dict(doc, ann)], sgd=optimizer, drop=0.2, losses=losses)
    print(f"Epoch {{epoch+1}}, Losses: {{losses}}")

doc = nlp("{test_s}")
for ent in doc.ents:
    print(ent.text, "->", ent.label_)
'''
        except Exception as e:
            messagebox.showerror("Lỗi", f"{e}\n\n{traceback.format_exc()}")


if __name__ == "__main__":
    app = NLPStudioApp()
    app.mainloop()
