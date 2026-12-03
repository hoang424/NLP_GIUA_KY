from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import base64
import io
import json
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

from .notebook_builder import CellSpec


def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "Tahoma", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


DEFAULT_VI_STOPWORDS = sorted({
    "và", "là", "của", "các", "những", "một", "trong", "cho", "với", "được",
    "có", "không", "đã", "đang", "sẽ", "từ", "đến", "về", "như", "khi",
    "thì", "mà", "nhưng", "vì", "nên", "rằng", "này", "đó", "kia", "ở",
    "tại", "bằng", "theo", "cũng", "rất", "lại", "ra", "vào", "lên", "xuống",
    "trên", "dưới", "qua", "bị", "do", "vẫn", "còn", "để", "hay", "hoặc",
    "chỉ", "nhiều", "hơn", "nhất", "sự", "việc", "nếu", "tuy", "nhiên",
})

POS_TAG_DESCRIPTIONS = {
    "N": "Danh từ",
    "Np": "Danh từ riêng",
    "Nc": "Danh từ chỉ loại",
    "Nu": "Danh từ đơn vị",
    "V": "Động từ",
    "A": "Tính từ",
    "P": "Đại từ",
    "R": "Phó từ",
    "L": "Định từ",
    "M": "Số từ",
    "E": "Giới từ",
    "C": "Liên từ phụ thuộc",
    "Cc": "Liên từ đẳng lập",
    "I": "Thán từ",
    "T": "Trợ từ / Tiểu từ",
    "Y": "Từ viết tắt",
    "Z": "Yếu tố cấu tạo từ",
    "X": "Không phân loại",
    "F": "Dấu câu",
}


@dataclass
class TaskResult:
    default_heading: str
    task_type: str
    summary_text: str
    cells: list[CellSpec]
    preview_pngs: list[bytes] = field(default_factory=list)
    export_df: pd.DataFrame | None = None
    export_json: Any = None
    imports: list[str] = field(default_factory=list)


def _format_stopwords_block(words: list[str], var_name: str = "STOPWORDS_VI", per_line: int = 8) -> str:
    if not words:
        return f"{var_name} = set()"
    chunks = [", ".join(repr(w) for w in words[i : i + per_line]) for i in range(0, len(words), per_line)]
    body = ",\n    ".join(chunks)
    return f"{var_name} = {{\n    {body},\n}}"


def find_vietnamese_font() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def fig_to_png_bytes_and_b64(fig) -> tuple[bytes, str]:
    plt = _get_plt()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    data = buf.getvalue()
    b64 = base64.b64encode(data).decode("ascii")
    return data, b64


def lazy_pattern_to_regex(pattern_text: str) -> str:
    """Chuyen mau kieu 'tiếng việt ... là ...' thanh regex hop le."""
    raw = pattern_text.strip()
    if not raw:
        return ""
    parts = [p.strip() for p in re.split(r"\.{3,}|…", raw)]
    parts = [p for p in parts if p]
    if not parts:
        return ""
    regex_parts = []
    for part in parts:
        words = part.split()
        escaped_words = [re.escape(w) for w in words]
        regex_parts.append(r"\s+".join(escaped_words))
    return r".*".join(regex_parts)


def read_text_or_docx(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".docx":
        with zipfile.ZipFile(filepath) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        paras = []
        for p in root.iter():
            if p.tag.endswith("}p"):
                texts = [el.text for el in p.iter() if el.tag.endswith("}t") and el.text]
                line = "".join(texts).strip()
                if line:
                    paras.append(line)
        return "\n".join(paras)

    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            with open(filepath, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _guess_columns(df: pd.DataFrame) -> tuple[str, str]:
    cols = [str(c) for c in df.columns]
    if not cols:
        return "", ""

    text_hints = ("text", "content", "comment", "review", "noi_dung", "van_ban", "cau", "poem", "tho", "title", "body")
    label_hints = ("label", "nhan", "class", "sentiment", "cam_xuc", "author", "tac_gia", "topic", "chu_de", "category")

    best_text = ""
    for c in cols:
        if any(h in c.lower() for h in text_hints):
            best_text = c
            break
    if not best_text:
        best_len = -1.0
        for c in cols:
            s = df[c].dropna().astype(str)
            if len(s) == 0:
                continue
            avg_l = float(s.str.len().mean())
            if avg_l > best_len:
                best_len = avg_l
                best_text = c
    if not best_text:
        best_text = cols[0]

    best_label = ""
    for c in cols:
        if c == best_text:
            continue
        if any(h in c.lower() for h in label_hints):
            best_label = c
            break
    if not best_label:
        for c in cols:
            if c == best_text:
                continue
            nunq = int(df[c].dropna().nunique())
            if 2 <= nunq <= 30:
                best_label = c
                break
    if not best_label:
        best_label = cols[1] if len(cols) > 1 else cols[0]

    return best_text, best_label


def inspect_tabular_source(paths: list[str]) -> dict[str, Any]:
    """Tu dong nhan dien cau truc Excel/CSV (1 file nhieu sheet, 1 sheet, hoac nhieu file)."""
    import pandas as pd

    clean_paths = [p for p in paths if p and os.path.exists(p)]
    if not clean_paths:
        raise FileNotFoundError("Không tìm thấy file dữ liệu hợp lệ.")

    if len(clean_paths) > 1:
        file_infos = []
        preview_rows = []
        for p in clean_paths:
            df = pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)
            tcol, _ = _guess_columns(df)
            file_infos.append({"file": os.path.basename(p), "rows": len(df), "columns": [str(c) for c in df.columns], "text_col": tcol})
            if len(preview_rows) < 5 and len(df) > 0:
                for _, row in df.head(2).iterrows():
                    preview_rows.append({"file": os.path.basename(p), "sample": str(row.get(tcol, ""))[:100]})
        return {
            "kind": "multi_file",
            "paths": clean_paths,
            "file_infos": file_infos,
            "columns": file_infos[0]["columns"] if file_infos else [],
            "guessed_text_col": file_infos[0]["text_col"] if file_infos else "",
            "guessed_label_col": "",
            "sheets": [],
            "guessed_test_sheet": "",
            "preview_df": pd.DataFrame(preview_rows),
            "summary": f"Đã nạp {len(clean_paths)} file (mỗi file là 1 nhãn: {', '.join(os.path.splitext(os.path.basename(p))[0] for p in clean_paths[:5])}{'...' if len(clean_paths) > 5 else ''})",
        }

    p = clean_paths[0]
    ext = os.path.splitext(p)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(p)
        cols = [str(c) for c in df.columns]
        tcol, lcol = _guess_columns(df)
        return {
            "kind": "single_sheet",
            "paths": clean_paths,
            "columns": cols,
            "guessed_text_col": tcol,
            "guessed_label_col": lcol,
            "sheets": [],
            "guessed_test_sheet": "",
            "preview_df": df.head(8),
            "summary": f"File CSV: {len(df)} dòng, {len(cols)} cột ({', '.join(cols)})",
        }

    sheets: dict[str, pd.DataFrame] = pd.read_excel(p, sheet_name=None)
    sheet_names = list(sheets.keys())
    if len(sheet_names) > 1:
        test_guess = ""
        for sn in sheet_names:
            if "test" in sn.lower():
                test_guess = sn
                break
        first_df = sheets[sheet_names[0]]
        cols = [str(c) for c in first_df.columns]
        tcol, lcol = _guess_columns(first_df)
        counts = ", ".join(f"{sn} ({len(df_s)} dòng)" for sn, df_s in sheets.items())
        preview_rows = []
        for sn, df_s in sheets.items():
            vals = df_s.fillna("").astype(str).agg(" ".join, axis=1).str.strip()
            vals = [v for v in vals if v]
            for v in vals[:2]:
                preview_rows.append({"Sheet": sn, "Nội dung mẫu": v[:120]})
        return {
            "kind": "multi_sheet",
            "paths": clean_paths,
            "sheets": sheet_names,
            "guessed_test_sheet": test_guess,
            "columns": cols,
            "guessed_text_col": tcol,
            "guessed_label_col": lcol,
            "preview_df": pd.DataFrame(preview_rows),
            "summary": f"Excel nhiều sheet ({len(sheet_names)} sheet): {counts}",
        }

    sn = sheet_names[0]
    df = sheets[sn]
    cols = [str(c) for c in df.columns]
    tcol, lcol = _guess_columns(df)
    return {
        "kind": "single_sheet",
        "paths": clean_paths,
        "sheets": sheet_names,
        "guessed_test_sheet": "",
        "columns": cols,
        "guessed_text_col": tcol,
        "guessed_label_col": lcol,
        "preview_df": df.head(8),
        "summary": f"Excel 1 sheet '{sn}': {len(df)} dòng, {len(cols)} cột ({', '.join(cols)})",
    }


def _path_for_code(path: str, use_relative_path: bool) -> str:
    return os.path.basename(path) if use_relative_path else path


def _filter_tokens_vi(
    text: str,
    use_pyvi: bool = True,
    lowercase: bool = True,
    remove_digits: bool = True,
    remove_stopwords: bool = False,
    min_len: int = 1,
    keep_compound_or_proper: bool = False,
) -> tuple[str, list[str]]:
    if use_pyvi:
        from pyvi import ViTokenizer
        raw_tok = ViTokenizer.tokenize(str(text).strip())
    else:
        raw_tok = str(text).strip()
    cleaned = re.sub(r"[^\w\s]", " ", raw_tok)
    raw_words = cleaned.split()

    out: list[str] = []
    stop_set = set(DEFAULT_VI_STOPWORDS)
    for w in raw_words:
        if remove_digits and any(ch.isdigit() for ch in w):
            continue
        if keep_compound_or_proper:
            is_compound = "_" in w
            is_proper = w[0].isupper() and len(w) > 1
            is_acronym = w.isupper() and len(w) >= 2
            if not (is_compound or is_proper or is_acronym):
                continue
        w_out = w.lower() if lowercase else w
        if len(w_out) < min_len:
            continue
        if remove_stopwords and w_out.lower() in stop_set:
            continue
        out.append(w_out)
    return raw_tok, out


# =============================================================================
# 1. TEXT PREPROCESSING, REGEX & WORDCLOUD
# =============================================================================

def run_text_preprocess(
    text: str,
    pattern_raw: str = "",
    use_lazy_pattern: bool = True,
    use_pyvi: bool = True,
    lowercase: bool = True,
    remove_stopwords: bool = False,
    min_len: int = 1,
    keep_compound_or_proper: bool = False,
    topk: int = 25,
) -> TaskResult:
    clean_input = text.strip()
    if not clean_input:
        raise ValueError("Vui lòng nhập hoặc mở file văn bản trước khi chạy.")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_input) if s.strip()]
    tokenized_str, tokens = _filter_tokens_vi(
        clean_input,
        use_pyvi=use_pyvi,
        lowercase=lowercase,
        remove_digits=True,
        remove_stopwords=remove_stopwords,
        min_len=min_len,
        keep_compound_or_proper=keep_compound_or_proper,
    )

    out1_lines = [f"Số câu tách được: {len(sentences)}"]
    for idx, s in enumerate(sentences, 1):
        out1_lines.append(f"  [{idx}] {s}")
    out1_lines.append(f"\nKết quả tách từ ({'PyVi' if use_pyvi else 'Khoảng trắng'} - {len(tokens)} từ):")
    out1_lines.append("  " + " ".join(tokens[:160]) + (" ..." if len(tokens) > 160 else ""))
    stdout1 = "\n".join(out1_lines)

    regex_pattern = lazy_pattern_to_regex(pattern_raw) if use_lazy_pattern else pattern_raw.strip()
    matched = [s for s in sentences if regex_pattern and re.search(regex_pattern, s, flags=re.IGNORECASE)]
    out2_lines = [f"Mẫu Regex sử dụng: r\"{regex_pattern}\"" if regex_pattern else "Không có mẫu tìm kiếm."]
    out2_lines.append(f"Số câu khớp mẫu: {len(matched)}")
    for idx, s in enumerate(matched, 1):
        out2_lines.append(f"  [{idx}] {s}")
    stdout2 = "\n".join(out2_lines)

    freq = Counter(tokens)
    top_freq = dict(freq.most_common(topk))
    out3_lines = [f"Top {len(top_freq)} từ xuất hiện nhiều nhất:"]
    for w, c in top_freq.items():
        out3_lines.append(f"  {w:<24} : {c}")
    stdout3 = "\n".join(out3_lines)

    font_path = find_vietnamese_font()
    if not top_freq:
        top_freq = {"empty": 1}
    import pandas as pd
    from wordcloud import WordCloud

    plt = _get_plt()
    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        font_path=font_path,
    ).generate_from_frequencies(top_freq)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout()
    png_bytes, img_b64 = fig_to_png_bytes_and_b64(fig)

    # Reproducible modular code cells (no inline imports)
    imports = ["import os", "import re", "from collections import Counter", "import matplotlib.pyplot as plt", "from wordcloud import WordCloud"]
    if use_pyvi:
        imports.append("from pyvi import ViTokenizer")

    text_repr = repr(clean_input)
    stop_block = (_format_stopwords_block(DEFAULT_VI_STOPWORDS, "STOPWORDS_VI") + "\n\n") if remove_stopwords else ""
    tok_expr = "ViTokenizer.tokenize(van_ban)" if use_pyvi else "van_ban"
    compound_guard = (
        "        if not ('_' in w or (w[0].isupper() and len(w) > 1) or (w.isupper() and len(w) >= 2)):\n            continue\n"
        if keep_compound_or_proper
        else ""
    )
    norm_expr = "w.lower()" if lowercase else "w"
    stop_guard = "        if w_norm.lower() in STOPWORDS_VI:\n            continue\n" if remove_stopwords else ""

    code1 = f"""{stop_block}def tach_cau(van_ban: str) -> list[str]:
    \"\"\"Tách đoạn văn bản tiếng Việt thành danh sách các câu.\"\"\"
    return [c.strip() for c in re.split(r"(?<=[.!?])\\s+", van_ban.strip()) if c.strip()]


def tach_va_loc_tu(van_ban: str) -> list[str]:
    \"\"\"Tách từ tiếng Việt và lọc bỏ dấu câu, chữ số theo cấu hình.\"\"\"
    van_ban_tach_tu = {tok_expr}
    van_ban_sach = re.sub(r"[^\\w\\s]", " ", van_ban_tach_tu)
    ket_qua = []
    for w in van_ban_sach.split():
        if any(ch.isdigit() for ch in w):
            continue
{compound_guard}        w_norm = {norm_expr}
        if len(w_norm) < {min_len}:
            continue
{stop_guard}        ket_qua.append(w_norm)
    return ket_qua


van_ban_goc = {text_repr}
ds_cau = tach_cau(van_ban_goc)
ds_tu = tach_va_loc_tu(van_ban_goc)

print(f"Số câu tách được: {{len(ds_cau)}}")
for i, cau in enumerate(ds_cau, 1):
    print(f"  [{{i}}] {{cau}}")
print(f"\\nTổng số từ sau lọc: {{len(ds_tu)}}")
print("Mẫu 30 từ đầu:", ds_tu[:30])
"""

    code2 = f"""def loc_cau_theo_mau(danh_sach_cau: list[str], mau_regex: str) -> list[str]:
    \"\"\"Lọc các câu khớp mẫu biểu thức chính quy (không phân biệt hoa/thường).\"\"\"
    if not mau_regex:
        return []
    return [c for c in danh_sach_cau if re.search(mau_regex, c, flags=re.IGNORECASE)]


mau_tim_kiem = r"{regex_pattern}"
ds_cau_khop = loc_cau_theo_mau(ds_cau, mau_tim_kiem)

print(f"Số câu khớp mẫu r'{{mau_tim_kiem}}': {{len(ds_cau_khop)}}")
for i, cau in enumerate(ds_cau_khop, 1):
    print(f"  [{{i}}] {{cau}}")
"""

    code3 = f"""def ve_wordcloud(danh_sach_tu: list[str], top_k: int = {topk}) -> dict[str, int]:
    \"\"\"Thống kê tần suất top_k từ phổ biến nhất và vẽ biểu đồ WordCloud.\"\"\"
    tan_suat = Counter(danh_sach_tu)
    top_tu = dict(tan_suat.most_common(top_k))

    font_candidates = [
        r"C:\\Windows\\Fonts\\arial.ttf",
        r"C:\\Windows\\Fonts\\segoeui.ttf",
        r"C:\\Windows\\Fonts\\tahoma.ttf",
    ]
    font_path = next((p for p in font_candidates if os.path.exists(p)), None)

    wc = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        font_path=font_path,
    ).generate_from_frequencies(top_tu or {{"empty": 1}})

    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"WordCloud Top {{top_k}} từ xuất hiện nhiều nhất")
    plt.tight_layout()
    plt.show()
    return top_tu


top_tan_suat = ve_wordcloud(ds_tu, top_k={topk})
for tu, so_lan in top_tan_suat.items():
    print(f"  {{tu:<22}} : {{so_lan}}")
"""

    cells = [
        CellSpec(markdown="Tách câu và tách từ tiếng Việt", code=code1, stdout=stdout1),
        CellSpec(markdown="Lọc câu khớp mẫu cấu trúc (Regex)", code=code2, stdout=stdout2),
        CellSpec(markdown="Thống kê tần suất từ và vẽ WordCloud", code=code3, stdout=stdout3, images_b64=[img_b64]),
    ]
    full_summary = f"{stdout1}\n\n{'=' * 45}\n{stdout2}\n\n{'=' * 45}\n{stdout3}"
    return TaskResult(
        default_heading="Tiền xử lý tiếng Việt, Regex & WordCloud",
        task_type="preprocess",
        summary_text=full_summary,
        cells=cells,
        preview_pngs=[png_bytes],
        export_df=pd.DataFrame(list(top_freq.items()), columns=["Từ", "Tần suất"]),
        imports=imports,
    )


# =============================================================================
# 2. TEXT CLASSIFICATION (MULTI-SHEET / SINGLE-SHEET / MULTI-FILE)
# =============================================================================

def run_classification(
    file_paths: list[str],
    mode: str,
    test_sheet: str = "Test",
    text_col: str = "text",
    label_col: str = "label",
    vectorizer: str = "tfidf",
    use_pyvi: bool = True,
    remove_intersect: bool = False,
    selected_models: list[str] | None = None,
    eval_mode: str = "kfold",
    k_folds: int = 5,
    test_size: float = 0.2,
    knn_k: int = 5,
    extra_test_texts: list[str] | None = None,
    use_relative_path: bool = True,
) -> TaskResult:
    import numpy as np
    import pandas as pd
    from pyvi import ViTokenizer
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC

    plt = _get_plt()

    clean_paths = [p for p in file_paths if p and os.path.exists(p)]
    if not clean_paths:
        raise ValueError("Vui lòng chọn file dữ liệu Excel/CSV trước khi chạy.")

    if not selected_models:
        selected_models = ["NaiveBayes", "KNN", "MaxEnt"]

    texts: list[str] = []
    labels: list[str] = []
    test_texts: list[str] = []

    if mode == "multi_file":
        for p in clean_paths:
            lbl = os.path.splitext(os.path.basename(p))[0]
            df_f = pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)
            col_use = text_col if text_col in df_f.columns else _guess_columns(df_f)[0]
            vals = df_f[col_use].dropna().astype(str).str.strip().tolist()
            vals = [v for v in vals if v]
            texts.extend(vals)
            labels.extend([lbl] * len(vals))
    elif mode == "multi_sheet":
        sheets = pd.read_excel(clean_paths[0], sheet_name=None)
        for sname, df_s in sheets.items():
            rows = df_s.fillna("").astype(str).agg(" ".join, axis=1).str.strip().tolist()
            rows = [r for r in rows if r]
            if test_sheet and sname.lower() == test_sheet.strip().lower():
                test_texts.extend(rows)
            else:
                texts.extend(rows)
                labels.extend([sname] * len(rows))
    else:
        p = clean_paths[0]
        df = pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)
        if text_col not in df.columns or label_col not in df.columns:
            raise ValueError(f"Không tìm thấy cột '{text_col}' hoặc '{label_col}'. Các cột hiện có: {list(df.columns)}")
        has_lbl = df[label_col].notna() & (df[label_col].astype(str).str.strip() != "")
        df_train = df[has_lbl & df[text_col].notna()]
        df_test = df[(~has_lbl) & df[text_col].notna()]
        texts = df_train[text_col].astype(str).tolist()
        labels = df_train[label_col].astype(str).tolist()
        test_texts = df_test[text_col].astype(str).tolist()

    if extra_test_texts:
        test_texts.extend([t.strip() for t in extra_test_texts if t.strip()])

    if len(texts) < 4 or len(set(labels)) < 2:
        raise ValueError("Cần ít nhất 2 lớp nhãn và tối thiểu 4 mẫu dữ liệu huấn luyện.")

    X_tok = [ViTokenizer.tokenize(t) if use_pyvi else t for t in texts]
    X_test_tok = [ViTokenizer.tokenize(t) if use_pyvi else t for t in test_texts]

    custom_stop = None
    if remove_intersect:
        class_vocabs: dict[str, set[str]] = {}
        for txt, lbl in zip(X_tok, labels):
            ws = set(re.sub(r"[^\w\s]", " ", txt.lower()).split())
            class_vocabs.setdefault(lbl, set()).update(ws)
        sets = list(class_vocabs.values())
        if len(sets) >= 2:
            custom_stop = sorted(sets[0].intersection(*sets[1:]))

    lbl_counts = Counter(labels)
    min_class_count = min(lbl_counts.values())
    actual_k = k_folds
    fold_note = ""
    if eval_mode == "kfold" and min_class_count < k_folds:
        actual_k = max(2, min_class_count)
        fold_note = f" (Lưu ý: lớp ít nhất chỉ có {min_class_count} mẫu -> tự điều chỉnh k={actual_k})"

    stdout1 = "\n".join([
        f"Tổng số mẫu huấn luyện: {len(texts)} | Số lớp: {len(lbl_counts)} {dict(lbl_counts)}",
        f"Số mẫu dự báo (Test): {len(test_texts)}",
        f"Tách từ PyVi: {'Có' if use_pyvi else 'Không'} | Vectorizer: {'TF-IDF' if vectorizer == 'tfidf' else 'BoW (CountVectorizer)'}",
        f"Loại từ giao giữa các lớp: {len(custom_stop) if custom_stop else 0} từ",
    ])

    model_defs: dict[str, Any] = {}
    if "NaiveBayes" in selected_models:
        model_defs["NaiveBayes"] = MultinomialNB()
    if "KNN" in selected_models:
        model_defs[f"KNN(cosine,k={knn_k})"] = KNeighborsClassifier(n_neighbors=min(knn_k, max(1, len(texts) - 2)), metric="cosine")
    if "MaxEnt" in selected_models:
        model_defs["MaxEnt(LogReg)"] = LogisticRegression(max_iter=1000, random_state=42)
    if "SVM" in selected_models:
        model_defs["SVM(linear)"] = SVC(kernel="linear", random_state=42)

    vec_cls = TfidfVectorizer if vectorizer == "tfidf" else CountVectorizer

    eval_rows = []
    trained_pipes: dict[str, Any] = {}
    for mname, clf in model_defs.items():
        pipe = make_pipeline(vec_cls(stop_words=custom_stop), clf)
        if eval_mode == "kfold":
            cv = StratifiedKFold(n_splits=actual_k, shuffle=True, random_state=42)
            res = cross_validate(
                pipe,
                X_tok,
                labels,
                cv=cv,
                scoring=[
                    "accuracy",
                    "precision_micro",
                    "recall_micro",
                    "f1_micro",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                ],
            )
            row = {
                "Model": mname,
                "Accuracy": float(res["test_accuracy"].mean()),
                "Prec-micro": float(res["test_precision_micro"].mean()),
                "Rec-micro": float(res["test_recall_micro"].mean()),
                "F1-micro": float(res["test_f1_micro"].mean()),
                "Prec-macro": float(res["test_precision_macro"].mean()),
                "Rec-macro": float(res["test_recall_macro"].mean()),
                "F1-macro": float(res["test_f1_macro"].mean()),
            }
        else:
            Xtr, Xte, ytr, yte = train_test_split(X_tok, labels, test_size=test_size, stratify=labels, random_state=42)
            pipe.fit(Xtr, ytr)
            yp = pipe.predict(Xte)
            row = {
                "Model": mname,
                "Accuracy": float(accuracy_score(yte, yp)),
                "Prec-micro": float(precision_score(yte, yp, average="micro", zero_division=0)),
                "Rec-micro": float(recall_score(yte, yp, average="micro", zero_division=0)),
                "F1-micro": float(f1_score(yte, yp, average="micro", zero_division=0)),
                "Prec-macro": float(precision_score(yte, yp, average="macro", zero_division=0)),
                "Rec-macro": float(recall_score(yte, yp, average="macro", zero_division=0)),
                "F1-macro": float(f1_score(yte, yp, average="macro", zero_division=0)),
            }
        eval_rows.append(row)
        pipe.fit(X_tok, labels)
        trained_pipes[mname] = pipe

    eval_df = pd.DataFrame(eval_rows)
    eval_header = (
        f"Phương pháp đánh giá: {actual_k}-Fold Cross-Validation{fold_note}"
        if eval_mode == "kfold"
        else f"Phương pháp đánh giá: Chia Train/Test ({int((1-test_size)*100)}/{int(test_size*100)})"
    )
    stdout2 = eval_header + "\n\n" + eval_df.to_string(index=False, float_format=lambda v: f"{v:.4f}")

    # Plot model comparison chart
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x_pos = np.arange(len(eval_rows))
    width = 0.25
    ax.bar(x_pos - width, [r["Accuracy"] for r in eval_rows], width, label="Accuracy", color="#2563EB")
    ax.bar(x_pos, [r["F1-micro"] for r in eval_rows], width, label="F1-micro", color="#10B981")
    ax.bar(x_pos + width, [r["F1-macro"] for r in eval_rows], width, label="F1-macro", color="#F59E0B")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r["Model"] for r in eval_rows])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Điểm số")
    ax.set_title("So sánh hiệu năng các mô hình phân lớp")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    png_bytes, img_b64 = fig_to_png_bytes_and_b64(fig)

    # Predict Test
    export_df = None
    if X_test_tok:
        pred_records = []
        lines3 = [f"Dự báo nhãn cho {len(test_texts)} mẫu Test:"]
        for i, raw_t in enumerate(test_texts):
            rec = {"Văn bản Test": raw_t}
            preds_str = []
            for mname, pipe in trained_pipes.items():
                pr = str(pipe.predict([X_test_tok[i]])[0])
                rec[mname] = pr
                preds_str.append(f"{mname}: {pr}")
            pred_records.append(rec)
            preview = raw_t.replace("\n", " ")[:75]
            lines3.append(f"  [Test {i+1}] \"{preview}...\"")
            lines3.append(f"            -> {' | '.join(preds_str)}")
        stdout3 = "\n".join(lines3)
        export_df = pd.DataFrame(pred_records)
    else:
        stdout3 = "Không có mẫu Test để dự báo (file không có sheet Test và không nhập câu thử)."

    # Generate 100%-faithful modular Python code (ONLY selected imports)
    vec_name = "TfidfVectorizer" if vectorizer == "tfidf" else "CountVectorizer"
    imports = [
        "from collections import Counter",
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        f"from sklearn.feature_extraction.text import {vec_name}",
        "from sklearn.pipeline import make_pipeline",
    ]
    if mode == "multi_file":
        imports.append("import os")
    if remove_intersect:
        imports.append("import re")
    if use_pyvi:
        imports.append("from pyvi import ViTokenizer")
    if eval_mode == "kfold":
        imports.append("from sklearn.model_selection import StratifiedKFold, cross_validate")
    else:
        imports.append("from sklearn.model_selection import train_test_split")
        imports.append("from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score")
    if "NaiveBayes" in selected_models:
        imports.append("from sklearn.naive_bayes import MultinomialNB")
    if "KNN" in selected_models:
        imports.append("from sklearn.neighbors import KNeighborsClassifier")
    if "MaxEnt" in selected_models:
        imports.append("from sklearn.linear_model import LogisticRegression")
    if "SVM" in selected_models:
        imports.append("from sklearn.svm import SVC")

    if mode == "multi_file":
        paths_list_code = [_path_for_code(p, use_relative_path) for p in clean_paths]
        load_fn = f"""def doc_du_lieu() -> tuple[list[str], list[str], list[str]]:
    \"\"\"Đọc nhiều file dữ liệu và dùng tên file làm nhãn lớp.\"\"\"
    ds_duong_dan = {paths_list_code}
    texts, labels, test_texts = [], [], []
    for fp in ds_duong_dan:
        nhan = os.path.splitext(os.path.basename(fp))[0]
        df_f = pd.read_csv(fp) if fp.lower().endswith(".csv") else pd.read_excel(fp)
        cot = "{text_col}" if "{text_col}" in df_f.columns else df_f.columns[0]
        vals = [v for v in df_f[cot].dropna().astype(str).str.strip().tolist() if v]
        texts.extend(vals)
        labels.extend([nhan] * len(vals))
    return texts, labels, test_texts
"""
    elif mode == "multi_sheet":
        fp_code = _path_for_code(clean_paths[0], use_relative_path)
        load_fn = f"""def doc_du_lieu() -> tuple[list[str], list[str], list[str]]:
    \"\"\"Đọc file Excel nhiều sheet, lấy tên sheet làm nhãn và tách riêng sheet Test.\"\"\"
    duong_dan = r"{fp_code}"
    sheets = pd.read_excel(duong_dan, sheet_name=None)
    texts, labels, test_texts = [], [], []
    for ten_sheet, df_s in sheets.items():
        dong = df_s.fillna("").astype(str).agg(" ".join, axis=1).str.strip().tolist()
        dong = [r for r in dong if r]
        if ten_sheet.lower() == "{test_sheet.strip().lower()}":
            test_texts.extend(dong)
        else:
            texts.extend(dong)
            labels.extend([ten_sheet] * len(dong))
    return texts, labels, test_texts
"""
    else:
        fp_code = _path_for_code(clean_paths[0], use_relative_path)
        load_fn = f"""def doc_du_lieu() -> tuple[list[str], list[str], list[str]]:
    \"\"\"Đọc bảng dữ liệu và tách mẫu có nhãn (Train) với mẫu chưa có nhãn (Test).\"\"\"
    duong_dan = r"{fp_code}"
    df = pd.read_csv(duong_dan) if duong_dan.lower().endswith(".csv") else pd.read_excel(duong_dan)
    co_nhan = df["{label_col}"].notna() & (df["{label_col}"].astype(str).str.strip() != "")
    df_train = df[co_nhan & df["{text_col}"].notna()]
    df_test = df[(~co_nhan) & df["{text_col}"].notna()]
    texts = df_train["{text_col}"].astype(str).tolist()
    labels = df_train["{label_col}"].astype(str).tolist()
    test_texts = df_test["{text_col}"].astype(str).tolist()
    return texts, labels, test_texts
"""

    extra_line = ""
    if extra_test_texts:
        extra_clean = [t.strip() for t in extra_test_texts if t.strip()]
        extra_line = f"\ntest_texts.extend({extra_clean})"

    tok_helper = (
        "def tien_xu_ly_ds(ds_van_ban: list[str]) -> list[str]:\n"
        "    \"\"\"Tách từ ghép tiếng Việt bằng PyVi cho danh sách văn bản.\"\"\"\n"
        "    return [ViTokenizer.tokenize(t) for t in ds_van_ban]\n"
        if use_pyvi
        else "def tien_xu_ly_ds(ds_van_ban: list[str]) -> list[str]:\n"
        "    return [str(t).strip() for t in ds_van_ban]\n"
    )

    if remove_intersect:
        intersect_fn = """

def tim_tu_giao_cac_lop(X_tok: list[str], labels: list[str]) -> list[str] | None:
    \"\"\"Tìm tập từ xuất hiện chung ở tất cả các lớp để loại bỏ khi vector hóa.\"\"\"
    tu_vung_lop = {}
    for txt, lbl in zip(X_tok, labels):
        ws = set(re.sub(r"[^\\w\\s]", " ", txt.lower()).split())
        tu_vung_lop.setdefault(lbl, set()).update(ws)
    ds_tap = list(tu_vung_lop.values())
    return sorted(ds_tap[0].intersection(*ds_tap[1:])) if len(ds_tap) >= 2 else None
"""
        intersect_call = "custom_stop = tim_tu_giao_cac_lop(X_tok, labels)"
    else:
        intersect_fn = ""
        intersect_call = "custom_stop = None"

    code1 = f"""{load_fn}

{tok_helper}{intersect_fn}

texts, labels, test_texts = doc_du_lieu(){extra_line}
X_tok = tien_xu_ly_ds(texts)
X_test_tok = tien_xu_ly_ds(test_texts)
{intersect_call}

print("Số mẫu huấn luyện:", len(texts), "| Phân bố lớp:", dict(Counter(labels)))
print("Số mẫu Test:", len(test_texts))
"""

    model_lines = []
    if "NaiveBayes" in selected_models:
        model_lines.append('        "NaiveBayes": MultinomialNB(),')
    if "KNN" in selected_models:
        model_lines.append(f'        "KNN(cosine,k={knn_k})": KNeighborsClassifier(n_neighbors={knn_k}, metric="cosine"),')
    if "MaxEnt" in selected_models:
        model_lines.append('        "MaxEnt(LogReg)": LogisticRegression(max_iter=1000, random_state=42),')
    if "SVM" in selected_models:
        model_lines.append('        "SVM(linear)": SVC(kernel="linear", random_state=42),')
    models_dict_str = "{\n" + "\n".join(model_lines) + "\n    }"

    if eval_mode == "kfold":
        eval_fn = f"""def danh_gia_mo_hinh(X_tok: list[str], labels: list[str], ds_mo_hinh: dict) -> tuple[pd.DataFrame, dict]:
    \"\"\"Đánh giá các mô hình bằng {actual_k}-Fold Cross-Validation và huấn luyện toàn bộ dữ liệu.\"\"\"
    cv = StratifiedKFold(n_splits={actual_k}, shuffle=True, random_state=42)
    ket_qua = []
    trained_pipes = {{}}

    for ten_mh, clf in ds_mo_hinh.items():
        pipe = make_pipeline({vec_name}(stop_words=custom_stop), clf)
        sc = cross_validate(
            pipe,
            X_tok,
            labels,
            cv=cv,
            scoring=[
                "accuracy", "precision_micro", "recall_micro", "f1_micro",
                "precision_macro", "recall_macro", "f1_macro",
            ],
        )
        ket_qua.append({{
            "Model": ten_mh,
            "Accuracy": sc["test_accuracy"].mean(),
            "Prec-micro": sc["test_precision_micro"].mean(),
            "Rec-micro": sc["test_recall_micro"].mean(),
            "F1-micro": sc["test_f1_micro"].mean(),
            "Prec-macro": sc["test_precision_macro"].mean(),
            "Rec-macro": sc["test_recall_macro"].mean(),
            "F1-macro": sc["test_f1_macro"].mean(),
        }})
        pipe.fit(X_tok, labels)
        trained_pipes[ten_mh] = pipe

    return pd.DataFrame(ket_qua), trained_pipes
"""
    else:
        eval_fn = f"""def danh_gia_mo_hinh(X_tok: list[str], labels: list[str], ds_mo_hinh: dict) -> tuple[pd.DataFrame, dict]:
    \"\"\"Đánh giá các mô hình trên tập chia Train/Test và huấn luyện lại trên toàn bộ dữ liệu.\"\"\"
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_tok, labels, test_size={test_size}, stratify=labels, random_state=42
    )
    ket_qua = []
    trained_pipes = {{}}

    for ten_mh, clf in ds_mo_hinh.items():
        pipe = make_pipeline({vec_name}(stop_words=custom_stop), clf)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        ket_qua.append({{
            "Model": ten_mh,
            "Accuracy": accuracy_score(y_te, y_pred),
            "Prec-micro": precision_score(y_te, y_pred, average="micro", zero_division=0),
            "Rec-micro": recall_score(y_te, y_pred, average="micro", zero_division=0),
            "F1-micro": f1_score(y_te, y_pred, average="micro", zero_division=0),
            "Prec-macro": precision_score(y_te, y_pred, average="macro", zero_division=0),
            "Rec-macro": recall_score(y_te, y_pred, average="macro", zero_division=0),
            "F1-macro": f1_score(y_te, y_pred, average="macro", zero_division=0),
        }})
        pipe.fit(X_tok, labels)
        trained_pipes[ten_mh] = pipe

    return pd.DataFrame(ket_qua), trained_pipes
"""

    code2 = f"""{eval_fn}

def ve_bieu_do_hieu_nang(bang_ket_qua: pd.DataFrame) -> None:
    \"\"\"Vẽ biểu đồ cột so sánh Accuracy, F1-micro và F1-macro giữa các mô hình.\"\"\"
    x = np.arange(len(bang_ket_qua))
    w = 0.25
    plt.figure(figsize=(8.5, 4.2))
    plt.bar(x - w, bang_ket_qua["Accuracy"], w, label="Accuracy")
    plt.bar(x, bang_ket_qua["F1-micro"], w, label="F1-micro")
    plt.bar(x + w, bang_ket_qua["F1-macro"], w, label="F1-macro")
    plt.xticks(x, bang_ket_qua["Model"])
    plt.ylim(0, 1.1)
    plt.ylabel("Điểm số")
    plt.title("So sánh hiệu năng các mô hình phân lớp")
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


ds_mo_hinh = {models_dict_str}
eval_df, trained_pipes = danh_gia_mo_hinh(X_tok, labels, ds_mo_hinh)
print(eval_df.to_string(index=False))
ve_bieu_do_hieu_nang(eval_df)
"""

    code3 = """def du_bao_tap_test(trained_pipes: dict, test_texts: list[str], X_test_tok: list[str]) -> pd.DataFrame | None:
    \"\"\"Dự báo nhãn cho tập văn bản Test bằng các mô hình đã huấn luyện.\"\"\"
    if not X_test_tok:
        return None
    ket_qua_du_bao = []
    for i, van_ban in enumerate(test_texts):
        dong = {"Văn bản Test": van_ban}
        for ten_mh, pipe in trained_pipes.items():
            dong[ten_mh] = pipe.predict([X_test_tok[i]])[0]
        ket_qua_du_bao.append(dong)
    return pd.DataFrame(ket_qua_du_bao)


pred_df = du_bao_tap_test(trained_pipes, test_texts, X_test_tok)
if pred_df is not None:
    print(pred_df.to_string(index=False))
else:
    print("Không có dữ liệu Test để dự báo.")
"""

    cells = [
        CellSpec(markdown="Đọc dữ liệu và tiền xử lý tiếng Việt", code=code1, stdout=stdout1),
        CellSpec(markdown="Huấn luyện, đánh giá mô hình và vẽ biểu đồ so sánh", code=code2, stdout=stdout2, images_b64=[img_b64]),
        CellSpec(markdown="Dự báo nhãn cho tập dữ liệu Test", code=code3, stdout=stdout3),
    ]
    full_summary = f"{stdout1}\n\n{'=' * 55}\n{stdout2}\n\n{'=' * 55}\n{stdout3}"
    return TaskResult(
        default_heading="Phân lớp văn bản & Đánh giá mô hình",
        task_type="classification",
        summary_text=full_summary,
        cells=cells,
        preview_pngs=[png_bytes],
        export_df=export_df if export_df is not None else eval_df,
        imports=imports,
    )


# =============================================================================
# 3. ADVANCED SENTIMENT: SEMI-SUPERVISED & TURNEY SO-PMI
# =============================================================================

def _load_sentiment_df(file_path: str | None, manual_lines: str | None, text_col: str, label_col: str) -> tuple[pd.DataFrame, str, str, bool]:
    import pandas as pd

    if file_path and os.path.exists(file_path):
        df = pd.read_csv(file_path) if file_path.lower().endswith(".csv") else pd.read_excel(file_path)
        return df, text_col, label_col, True

    raw_lines = [ln.strip() for ln in (manual_lines or "").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError("Vui lòng chọn file dữ liệu hoặc nhập danh sách bình luận.")
    records = []
    for ln in raw_lines:
        if "|" in ln:
            parts = ln.rsplit("|", 1)
            records.append({"comment": parts[0].strip(), "label": parts[1].strip()})
        else:
            records.append({"comment": ln, "label": ""})
    return pd.DataFrame(records), "comment", "label", False


def run_semi_supervised(
    file_path: str | None,
    manual_lines: str | None,
    text_col: str = "comment",
    label_col: str = "label",
    algo: str = "self_training",
    threshold: float = 0.65,
    use_relative_path: bool = True,
) -> TaskResult:
    import numpy as np
    import pandas as pd
    from pyvi import ViTokenizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

    plt = _get_plt()
    df, tcol, lcol, from_file = _load_sentiment_df(file_path, manual_lines, text_col, label_col)
    if tcol not in df.columns or lcol not in df.columns:
        raise ValueError(f"Thiếu cột '{tcol}' hoặc '{lcol}'. Các cột có sẵn: {list(df.columns)}")

    raw_texts = df[tcol].fillna("").astype(str).tolist()
    texts_tok = [ViTokenizer.tokenize(t) for t in raw_texts]
    raw_y = df[lcol].tolist()

    unique_lbls = sorted({
        str(v).strip()
        for v in raw_y
        if pd.notna(v) and str(v).strip().lower() not in ("", "-1", "nan", "none")
    })
    if len(unique_lbls) < 2:
        raise ValueError("Dữ liệu bán giám sát cần có ít nhất 2 nhãn đã gán sẵn (ví dụ 'pos' và 'neg').")

    lbl2id = {lbl: i for i, lbl in enumerate(unique_lbls)}
    id2lbl = {i: lbl for lbl, i in lbl2id.items()}
    y_semi = np.array([
        lbl2id[str(v).strip()]
        if (pd.notna(v) and str(v).strip() in lbl2id)
        else -1
        for v in raw_y
    ])

    X = TfidfVectorizer().fit_transform(texts_tok)
    if algo == "label_spreading":
        n_comp = min(50, max(2, X.shape[0] - 1), max(2, X.shape[1] - 1))
        X_dense = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X) if X.shape[1] > 2 else X.toarray()
        model = LabelSpreading(kernel="knn", n_neighbors=min(7, max(2, len(raw_texts) - 1)))
        model.fit(X_dense, y_semi)
        preds = [id2lbl[int(p)] for p in model.predict(X_dense)]
        algo_name = "LabelSpreading (KNN)"
    else:
        model = SelfTrainingClassifier(LogisticRegression(max_iter=1000, random_state=42), threshold=threshold)
        model.fit(X, y_semi)
        preds = [id2lbl[int(p)] for p in model.predict(X)]
        algo_name = f"SelfTrainingClassifier (threshold={threshold})"

    dist = dict(Counter(preds))
    out_lines = [
        f"Thuật toán: {algo_name}",
        f"Tổng số mẫu: {len(raw_texts)} | Đã gán nhãn sẵn: {int((y_semi != -1).sum())} | Tự gán nhãn: {int((y_semi == -1).sum())}",
        f"Phân bố nhãn sau huấn luyện: {dist}\n",
        "=== XEM TRƯỚC 25 MẪU ĐẦU TIÊN ===",
    ]
    for i in range(min(25, len(raw_texts))):
        orig = "Chưa nhãn" if y_semi[i] == -1 else id2lbl[int(y_semi[i])]
        out_lines.append(f"  [{i+1:02d}] ({orig:<10} -> {preds[i]:<10}) {raw_texts[i][:80]}")
    stdout = "\n".join(out_lines)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(list(dist.keys()), list(dist.values()), color=["#2563EB", "#10B981", "#F59E0B", "#EF4444"][: len(dist)])
    ax.set_title(f"Phân bố nhãn ({algo_name})")
    ax.set_ylabel("Số lượng bình luận")
    fig.tight_layout()
    png_bytes, img_b64 = fig_to_png_bytes_and_b64(fig)

    out_df = df.copy()
    out_df["nhan_du_bao"] = preds

    if from_file and file_path:
        fp_code = _path_for_code(file_path, use_relative_path)
        data_code = f'df_cam_xuc = pd.read_csv(r"{fp_code}") if r"{fp_code}".lower().endswith(".csv") else pd.read_excel(r"{fp_code}")'
    else:
        data_code = f'df_cam_xuc = pd.DataFrame({df.to_dict(orient="list")!r})'

    imports = [
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "from pyvi import ViTokenizer",
        "from sklearn.feature_extraction.text import TfidfVectorizer",
    ]
    if algo == "label_spreading":
        imports.extend([
            "from sklearn.decomposition import TruncatedSVD",
            "from sklearn.semi_supervised import LabelSpreading",
        ])
        train_fn = """def huan_luyen_ban_giam_sat(X_tok: list[str], y_semi: np.ndarray, id2lbl: dict) -> list[str]:
    \"\"\"Vector hóa TF-IDF, giảm chiều SVD và lan truyền nhãn với LabelSpreading.\"\"\"
    X = TfidfVectorizer().fit_transform(X_tok)
    n_comp = min(50, max(2, X.shape[0] - 1), max(2, X.shape[1] - 1))
    X_dense = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X) if X.shape[1] > 2 else X.toarray()
    clf = LabelSpreading(kernel="knn", n_neighbors=min(7, max(2, len(X_tok) - 1)))
    clf.fit(X_dense, y_semi)
    return [id2lbl[int(p)] for p in clf.predict(X_dense)]
"""
    else:
        imports.extend([
            "from sklearn.linear_model import LogisticRegression",
            "from sklearn.semi_supervised import SelfTrainingClassifier",
        ])
        train_fn = f"""def huan_luyen_ban_giam_sat(X_tok: list[str], y_semi: np.ndarray, id2lbl: dict) -> list[str]:
    \"\"\"Vector hóa TF-IDF và huấn luyện SelfTrainingClassifier.\"\"\"
    X = TfidfVectorizer().fit_transform(X_tok)
    clf = SelfTrainingClassifier(LogisticRegression(max_iter=1000, random_state=42), threshold={threshold})
    clf.fit(X, y_semi)
    return [id2lbl[int(p)] for p in clf.predict(X)]
"""

    stdout_semi_1 = f"Tổng số mẫu: {len(raw_texts)} | Đã gán nhãn sẵn: {int((y_semi != -1).sum())} | Chưa có nhãn: {int((y_semi == -1).sum())}"
    stdout_semi_2 = f"Đã huấn luyện xong mô hình: {algo_name}\nPhân bố nhãn sau dự báo: {dist}"
    stdout_semi_3 = "\n".join(out_lines[3:])

    code_semi_1 = f"""def ma_hoa_nhan_ban_giam_sat(df: pd.DataFrame, cot_text: str, cot_nhan: str):
    \"\"\"Tách từ tiếng Việt và chuyển nhãn chưa gán thành -1.\"\"\"
    X_tok = [ViTokenizer.tokenize(str(t)) for t in df[cot_text].fillna("")]
    raw_y = df[cot_nhan].tolist()
    ds_nhan = sorted({{
        str(v).strip() for v in raw_y
        if pd.notna(v) and str(v).strip().lower() not in ("", "-1", "nan", "none")
    }})
    lbl2id = {{lbl: i for i, lbl in enumerate(ds_nhan)}}
    id2lbl = {{i: lbl for lbl, i in lbl2id.items()}}
    y_semi = np.array([
        lbl2id[str(v).strip()] if (pd.notna(v) and str(v).strip() in lbl2id) else -1
        for v in raw_y
    ])
    return X_tok, y_semi, id2lbl


{data_code}
X_tok_semi, y_semi, id2lbl_semi = ma_hoa_nhan_ban_giam_sat(df_cam_xuc, "{tcol}", "{lcol}")
print(f"Tổng mẫu: {{len(X_tok_semi)}} | Đã gán nhãn: {{(y_semi != -1).sum()}} | Chưa nhãn: {{(y_semi == -1).sum()}}")
"""

    code_semi_2 = f"""{train_fn}

df_cam_xuc["nhan_du_bao"] = huan_luyen_ban_giam_sat(X_tok_semi, y_semi, id2lbl_semi)
print("Phân bố nhãn sau dự báo:")
print(df_cam_xuc["nhan_du_bao"].value_counts())
"""

    code_semi_3 = f"""def ve_phan_bo_nhan(df: pd.DataFrame, cot_kq: str = "nhan_du_bao") -> None:
    \"\"\"Hiển thị mẫu dự báo và vẽ biểu đồ phân bố nhãn.\"\"\"
    print(df[["{tcol}", "{lcol}", cot_kq]].head(20).to_string(index=False))
    counts = df[cot_kq].value_counts()
    plt.figure(figsize=(6.5, 3.8))
    counts.plot(kind="bar", color=["#2563EB", "#10B981", "#F59E0B", "#EF4444"][: len(counts)])
    plt.title("Phân bố nhãn sau học bán giám sát ({algo_name})")
    plt.ylabel("Số lượng bình luận")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


ve_phan_bo_nhan(df_cam_xuc)
"""

    return TaskResult(
        default_heading="Phân tích cảm xúc bán giám sát (Semi-Supervised)",
        task_type="semi_supervised",
        summary_text=stdout,
        cells=[
            CellSpec(markdown="Đọc dữ liệu và mã hóa nhãn bán giám sát", code=code_semi_1, stdout=stdout_semi_1),
            CellSpec(markdown="Huấn luyện mô hình tự gán nhãn", code=code_semi_2, stdout=stdout_semi_2),
            CellSpec(markdown="Thống kê kết quả và vẽ biểu đồ phân bố nhãn", code=code_semi_3, stdout=stdout_semi_3, images_b64=[img_b64]),
        ],
        preview_pngs=[png_bytes],
        export_df=out_df,
        imports=imports,
    )


def _tokenize_seed_phrase(phrase: str) -> str:
    from pyvi import ViTokenizer

    tok = ViTokenizer.tokenize(phrase.strip()).lower()
    return tok.split()[0] if tok.split() else phrase.strip().lower().replace(" ", "_")


def run_turney_sopmi(
    file_path: str | None,
    manual_lines: str | None,
    text_col: str = "comment",
    pos_seeds_raw: str = "tốt, hay, hữu ích, tuyệt vời, thông minh",
    neg_seeds_raw: str = "xấu, tệ, nguy hiểm, lo ngại, thất nghiệp",
    use_relative_path: bool = True,
) -> TaskResult:
    plt = _get_plt()
    df, tcol, _, from_file = _load_sentiment_df(file_path, manual_lines, text_col, "label")
    if tcol not in df.columns:
        raise ValueError(f"Thiếu cột '{tcol}'. Các cột hiện có: {list(df.columns)}")

    pos_seeds = sorted({_tokenize_seed_phrase(s) for s in pos_seeds_raw.split(",") if s.strip()})
    neg_seeds = sorted({_tokenize_seed_phrase(s) for s in neg_seeds_raw.split(",") if s.strip()})
    pos_set, neg_set = set(pos_seeds), set(neg_seeds)

    raw_texts = df[tcol].fillna("").astype(str).tolist()
    doc_sets: list[set[str]] = []
    for t in raw_texts:
        _, toks = _filter_tokens_vi(t, use_pyvi=True, lowercase=True, remove_stopwords=True, min_len=2)
        doc_sets.append(set(toks))

    hits_pos = sum(1 for ds in doc_sets if ds & pos_set)
    hits_neg = sum(1 for ds in doc_sets if ds & neg_set)
    vocab = sorted({w for ds in doc_sets for w in ds} - pos_set - neg_set)

    eps = 0.5
    so_word: dict[str, float] = {}
    for w in vocab:
        h_wp = sum(1 for ds in doc_sets if (w in ds) and (ds & pos_set))
        h_wn = sum(1 for ds in doc_sets if (w in ds) and (ds & neg_set))
        so_word[w] = math.log2(((h_wp + eps) * (hits_neg + eps)) / ((h_wn + eps) * (hits_pos + eps)))

    top_pos = sorted(so_word.items(), key=lambda x: x[1], reverse=True)[:15]
    top_neg = sorted(so_word.items(), key=lambda x: x[1])[:15]

    scores = []
    pred_lbls = []
    for ds in doc_sets:
        vals = [so_word[w] for w in ds if w in so_word]
        # Give bonus if seed words themselves appear directly
        vals.extend([1.0 for w in ds if w in pos_set])
        vals.extend([-1.0 for w in ds if w in neg_set])
        sc = sum(vals) / len(vals) if vals else 0.0
        scores.append(sc)
        pred_lbls.append("Positive" if sc >= 0 else "Negative")

    dist = dict(Counter(pred_lbls))
    out_lines = [
        f"Seed tích cực (đã tách từ): {pos_seeds}",
        f"Seed tiêu cực (đã tách từ): {neg_seeds}",
        f"Số câu: {len(raw_texts)} | Số câu chứa seed Pos={hits_pos}, seed Neg={hits_neg}",
        f"Phân bố SO-PMI: {dist}\n",
        "=== TOP TỪ TÍCH CỰC NHẤT (SO > 0) ===",
        "  " + ", ".join(f"{w} ({v:+.2f})" for w, v in top_pos),
        "\n=== TOP TỪ TIÊU CỰC NHẤT (SO < 0) ===",
        "  " + ", ".join(f"{w} ({v:+.2f})" for w, v in top_neg),
        "\n=== KẾT QUẢ 20 BÌNH LUẬN ĐẦU TIÊN ===",
    ]
    for i in range(min(20, len(raw_texts))):
        out_lines.append(f"  [{i+1:02d}] SO={scores[i]:+.3f} ({pred_lbls[i]:<8}) | {raw_texts[i][:75]}")
    stdout = "\n".join(out_lines)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(list(dist.keys()), list(dist.values()), color=["#10B981" if k == "Positive" else "#EF4444" for k in dist.keys()])
    ax.set_title("Phân bố cảm xúc theo Turney SO-PMI")
    ax.set_ylabel("Số lượng bình luận")
    fig.tight_layout()
    png_bytes, img_b64 = fig_to_png_bytes_and_b64(fig)

    out_df = df.copy()
    out_df["SO_score"] = scores
    out_df["SO_label"] = pred_lbls

    if from_file and file_path:
        fp_code = _path_for_code(file_path, use_relative_path)
        data_code = f'df_sopmi = pd.read_csv(r"{fp_code}") if r"{fp_code}".lower().endswith(".csv") else pd.read_excel(r"{fp_code}")'
    else:
        data_code = f'df_sopmi = pd.DataFrame({df[[tcol]].to_dict(orient="list")!r})'

    imports = [
        "import math",
        "import re",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "from pyvi import ViTokenizer",
    ]
    stop_block = _format_stopwords_block(DEFAULT_VI_STOPWORDS, "STOPWORDS_VI")

    stdout_t1 = f"Số bình luận: {len(raw_texts)} | Seed tích cực: {pos_seeds} | Seed tiêu cực: {neg_seeds}"
    stdout_t2 = "\n".join(out_lines[4:8])
    stdout_t3 = f"Phân bố SO-PMI: {dist}\n" + "\n".join(out_lines[8:])

    code_t1 = f"""{stop_block}


def tach_tap_tu(van_ban: str) -> set[str]:
    \"\"\"Tách từ tiếng Việt bằng PyVi và trả về tập từ sạch của một bình luận.\"\"\"
    sach = re.sub(r"[^\\w\\s]", " ", ViTokenizer.tokenize(str(van_ban)).lower())
    return {{w for w in sach.split() if len(w) >= 2 and not any(c.isdigit() for c in w) and w not in STOPWORDS_VI}}


{data_code}
pos_set = set({pos_seeds})
neg_set = set({neg_seeds})
doc_sets = [tach_tap_tu(t) for t in df_sopmi["{tcol}"].fillna("")]
print(f"Đã xử lý {{len(doc_sets)}} bình luận.")
"""

    code_t2 = """def tinh_sopmi_tu_vung(doc_sets: list[set[str]], pos_set: set[str], neg_set: set[str], eps: float = 0.5) -> dict[str, float]:
    \"\"\"Tính điểm định hướng cảm xúc SO(w) = PMI(w, pos) - PMI(w, neg) cho từng từ.\"\"\"
    hits_pos = sum(1 for ds in doc_sets if ds & pos_set)
    hits_neg = sum(1 for ds in doc_sets if ds & neg_set)
    vocab = sorted({w for ds in doc_sets for w in ds} - pos_set - neg_set)

    so_word = {}
    for w in vocab:
        h_wp = sum(1 for ds in doc_sets if (w in ds) and (ds & pos_set))
        h_wn = sum(1 for ds in doc_sets if (w in ds) and (ds & neg_set))
        so_word[w] = math.log2(((h_wp + eps) * (hits_neg + eps)) / ((h_wn + eps) * (hits_pos + eps)))
    return so_word


so_word = tinh_sopmi_tu_vung(doc_sets, pos_set, neg_set)
print("Top từ tích cực:", sorted(so_word.items(), key=lambda x: x[1], reverse=True)[:10])
print("Top từ tiêu cực:", sorted(so_word.items(), key=lambda x: x[1])[:10])
"""

    code_t3 = f"""def phan_loai_binh_luan_sopmi(
    df: pd.DataFrame,
    doc_sets: list[set[str]],
    so_word: dict[str, float],
    pos_set: set[str],
    neg_set: set[str],
) -> pd.DataFrame:
    \"\"\"Tính điểm cảm xúc trung bình của từng bình luận và gán nhãn Positive/Negative.\"\"\"
    scores = []
    for ds in doc_sets:
        vals = [so_word[w] for w in ds if w in so_word]
        vals.extend(1.0 for w in ds if w in pos_set)
        vals.extend(-1.0 for w in ds if w in neg_set)
        scores.append(sum(vals) / len(vals) if vals else 0.0)

    ket_qua = df.copy()
    ket_qua["SO_score"] = scores
    ket_qua["SO_label"] = ket_qua["SO_score"].apply(lambda x: "Positive" if x >= 0 else "Negative")
    return ket_qua


df_sopmi = phan_loai_binh_luan_sopmi(df_sopmi, doc_sets, so_word, pos_set, neg_set)
print(df_sopmi["SO_label"].value_counts())
print(df_sopmi[["{tcol}", "SO_score", "SO_label"]].head(15).to_string(index=False))

counts = df_sopmi["SO_label"].value_counts()
plt.figure(figsize=(6.5, 3.8))
counts.plot(kind="bar", color=["#10B981" if k == "Positive" else "#EF4444" for k in counts.index])
plt.title("Phân bố cảm xúc theo Turney SO-PMI")
plt.ylabel("Số lượng bình luận")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
"""

    return TaskResult(
        default_heading="Phân tích cảm xúc không giám sát (Turney SO-PMI)",
        task_type="turney_sopmi",
        summary_text=stdout,
        cells=[
            CellSpec(markdown="Đọc dữ liệu và trích xuất tập từ vựng mỗi bình luận", code=code_t1, stdout=stdout_t1),
            CellSpec(markdown="Tính điểm phân cực từ vựng theo công thức Turney SO-PMI", code=code_t2, stdout=stdout_t2),
            CellSpec(markdown="Phân loại cảm xúc bình luận và trực quan hóa", code=code_t3, stdout=stdout_t3, images_b64=[img_b64]),
        ],
        preview_pngs=[png_bytes],
        export_df=out_df,
        imports=imports,
    )


# =============================================================================
# 4. CLUSTERING & TOPIC MODELING (LSA / LDA + K-MEANS & K-MEDOIDS COSINE)
# =============================================================================

def kmedoids_pam_cosine(X_dense: np.ndarray, n_clusters: int = 3, max_iter: int = 100, random_state: int = 42):
    import numpy as np
    from sklearn.metrics.pairwise import cosine_distances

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


def run_clustering_topic(
    file_path: str,
    text_col: str,
    k_clusters: int = 5,
    topic_method: str = "lsa",
    vectorizer: str = "tfidf",
    use_pyvi: bool = True,
    remove_stopwords: bool = True,
    top_words_n: int = 10,
    use_relative_path: bool = True,
) -> TaskResult:
    if not file_path or not os.path.exists(file_path):
        raise ValueError("Vui lòng chọn file Excel/CSV cần gom nhóm.")

    import numpy as np
    import pandas as pd
    from pyvi import ViTokenizer
    from sklearn.cluster import KMeans
    from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.metrics import silhouette_score

    plt = _get_plt()

    df = pd.read_csv(file_path) if file_path.lower().endswith(".csv") else pd.read_excel(file_path)
    if text_col not in df.columns:
        raise ValueError(f"Không thấy cột '{text_col}'. Các cột hiện có: {list(df.columns)}")

    df = df[df[text_col].notna()].copy()
    raw_texts = df[text_col].astype(str).tolist()
    if len(raw_texts) < 3:
        raise ValueError("Cần ít nhất 3 văn bản để gom nhóm.")

    texts_tok = [ViTokenizer.tokenize(t) if use_pyvi else t for t in raw_texts]
    k = min(k_clusters, max(2, len(texts_tok) - 1))

    use_lda = topic_method == "lda"
    stop_w = DEFAULT_VI_STOPWORDS if remove_stopwords else None
    vec_cls = CountVectorizer if (use_lda or vectorizer == "bow") else TfidfVectorizer
    vec = vec_cls(stop_words=stop_w, min_df=1)
    X = vec.fit_transform(texts_tok)
    terms = np.array(vec.get_feature_names_out())

    if use_lda:
        reducer = LatentDirichletAllocation(n_components=k, random_state=42)
    else:
        n_comp = min(k, max(2, X.shape[1] - 1), max(2, X.shape[0] - 1))
        reducer = TruncatedSVD(n_components=n_comp, random_state=42)
    X_red = reducer.fit_transform(X)

    km_labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_red)
    sil_km = float(silhouette_score(X_red, km_labels)) if len(set(km_labels)) > 1 else 0.0

    kmed_labels, medoids = kmedoids_pam_cosine(X_red, n_clusters=k, random_state=42)
    sil_kmed = float(silhouette_score(X_red, kmed_labels, metric="cosine")) if len(set(kmed_labels)) > 1 else 0.0

    out1_lines = [
        f"Số văn bản: {len(texts_tok)} | Số đặc trưng từ vựng: {X.shape[1]}",
        f"Phương pháp trích chủ đề: {'LDA (LatentDirichletAllocation)' if use_lda else 'LSA (TruncatedSVD)'} | K = {k}\n",
        f"=== TOP {top_words_n} TỪ KHÓA ĐẶC TRƯNG MỖI CHỦ ĐỀ ===",
    ]
    for idx, comp in enumerate(reducer.components_):
        top_w = terms[np.argsort(comp)[::-1][:top_words_n]]
        out1_lines.append(f"  Chủ đề {idx}: {', '.join(top_w)}")
    stdout1 = "\n".join(out1_lines)

    out2_lines = [
        f"K-Means   Silhouette (Euclidean): {sil_km:.4f} | Phân bố cụm: {dict(Counter(km_labels))}",
        f"K-Medoids Silhouette (Cosine)   : {sil_kmed:.4f} | Phân bố cụm: {dict(Counter(kmed_labels))}\n",
        "=== VĂN BẢN ĐẠI DIỆN (MEDOID) TỪNG CỤM K-MEDOIDS ===",
    ]
    for ci, mid in enumerate(medoids):
        snippet = raw_texts[int(mid)].replace("\n", " ")[:100]
        out2_lines.append(f"  Cụm {ci} (dòng #{int(mid)}): {snippet}...")
    stdout2 = "\n".join(out2_lines)

    # Visualization: 2D SVD projection of clusters
    coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X) if X.shape[1] >= 2 else np.column_stack([X_red[:, 0], np.zeros(len(X_red))])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].scatter(coords[:, 0], coords[:, 1], c=km_labels, cmap="tab10", alpha=0.8)
    axes[0].set_title(f"K-Means (Silhouette={sil_km:.3f})")
    axes[1].scatter(coords[:, 0], coords[:, 1], c=kmed_labels, cmap="tab10", alpha=0.8)
    axes[1].scatter(coords[medoids, 0], coords[medoids, 1], c="red", marker="X", s=120, label="Medoids")
    axes[1].set_title(f"K-Medoids Cosine (Silhouette={sil_kmed:.3f})")
    axes[1].legend()
    fig.tight_layout()
    png_bytes, img_b64 = fig_to_png_bytes_and_b64(fig)

    out_df = df.copy()
    out_df["kmeans_cluster"] = km_labels
    out_df["kmedoids_cluster"] = kmed_labels

    fp_code = _path_for_code(file_path, use_relative_path)
    vec_code = "CountVectorizer" if (use_lda or vectorizer == "bow") else "TfidfVectorizer"
    red_cls = "LatentDirichletAllocation" if use_lda else "TruncatedSVD"

    imports = [
        "from collections import Counter",
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        f"from sklearn.feature_extraction.text import {vec_code}",
        "from sklearn.decomposition import TruncatedSVD",
        "from sklearn.cluster import KMeans",
        "from sklearn.metrics import silhouette_score",
        "from sklearn.metrics.pairwise import cosine_distances",
    ]
    if use_lda:
        imports.append("from sklearn.decomposition import LatentDirichletAllocation")
    if use_pyvi:
        imports.append("from pyvi import ViTokenizer")

    stop_block = (_format_stopwords_block(DEFAULT_VI_STOPWORDS, "STOPWORDS_CLUSTER") + "\n\n") if remove_stopwords else ""
    stop_arg = "list(STOPWORDS_CLUSTER)" if remove_stopwords else "None"
    tok_line = '[ViTokenizer.tokenize(t) for t in df_cluster[cot_text].astype(str)]' if use_pyvi else '[str(t) for t in df_cluster[cot_text].astype(str)]'
    red_line = (
        f"reducer = {red_cls}(n_components=k, random_state=42)"
        if use_lda
        else "reducer = TruncatedSVD(n_components=min(k, max(2, X.shape[1] - 1), max(2, X.shape[0] - 1)), random_state=42)"
    )

    code1 = f"""{stop_block}def trich_xuat_chu_de(duong_dan: str, cot_text: str, k: int = {k}):
    \"\"\"Đọc dữ liệu, vector hóa văn bản và trích xuất k chủ đề.\"\"\"
    df_cluster = pd.read_csv(duong_dan) if duong_dan.lower().endswith(".csv") else pd.read_excel(duong_dan)
    df_cluster = df_cluster[df_cluster[cot_text].notna()].copy()
    raw_texts = df_cluster[cot_text].astype(str).tolist()
    texts_tok = {tok_line}

    vec = {vec_code}(stop_words={stop_arg}, min_df=1)
    X_mat = vec.fit_transform(texts_tok)
    terms = np.array(vec.get_feature_names_out())

    {red_line.replace("X.", "X_mat.")}
    X_red = reducer.fit_transform(X_mat)
    return df_cluster, raw_texts, X_mat, X_red, terms, reducer


df_cluster, raw_texts_cluster, X_cluster, X_red_cluster, terms_cluster, topic_model = trich_xuat_chu_de(r"{fp_code}", "{text_col}", k={k})
for i, comp in enumerate(topic_model.components_):
    print(f"Chủ đề {{i}}:", ", ".join(terms_cluster[np.argsort(comp)[::-1][:{top_words_n}]]))
"""

    code2 = f"""def kmedoids_pam_cosine(X_mat: np.ndarray, n_clusters: int, max_iter: int = 100, seed: int = 42):
    \"\"\"Thuật toán phân cụm K-Medoids (PAM) sử dụng khoảng cách Cosine.\"\"\"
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


def chay_phan_cum(X_red: np.ndarray, raw_texts: list[str], k: int = {k}):
    \"\"\"Chạy song song K-Means và K-Medoids (Cosine), tính điểm Silhouette.\"\"\"
    km_labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_red)
    sil_km = silhouette_score(X_red, km_labels) if len(set(km_labels)) > 1 else 0.0

    kmed_labels, medoids = kmedoids_pam_cosine(X_red, k)
    sil_kmed = silhouette_score(X_red, kmed_labels, metric="cosine") if len(set(kmed_labels)) > 1 else 0.0

    print(f"K-Means   Silhouette: {{sil_km:.4f}} | Phân bố: {{dict(Counter(km_labels))}}")
    print(f"K-Medoids Silhouette: {{sil_kmed:.4f}} | Phân bố: {{dict(Counter(kmed_labels))}}")
    print("\\nVăn bản đại diện (Medoids):")
    for ci, mid in enumerate(medoids):
        print(f"  Cụm {{ci}} (dòng #{{mid}}): {{raw_texts[int(mid)][:90]}}...")
    return km_labels, kmed_labels, medoids, sil_km, sil_kmed


km_labels, kmed_labels, medoids, sil_km, sil_kmed = chay_phan_cum(X_red_cluster, raw_texts_cluster, k={k})
"""

    code3 = """def ve_bieu_do_phan_cum(X_mat, X_red, km_labels, kmed_labels, medoids, sil_km: float, sil_kmed: float) -> None:
    \"\"\"Giảm chiều về 2D bằng SVD và vẽ biểu đồ so sánh K-Means với K-Medoids.\"\"\"
    coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X_mat) if X_mat.shape[1] >= 2 else np.column_stack([X_red[:, 0], np.zeros(len(X_red))])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].scatter(coords[:, 0], coords[:, 1], c=km_labels, cmap="tab10", alpha=0.8)
    axes[0].set_title(f"K-Means (Silhouette={sil_km:.3f})")
    axes[1].scatter(coords[:, 0], coords[:, 1], c=kmed_labels, cmap="tab10", alpha=0.8)
    axes[1].scatter(coords[medoids, 0], coords[medoids, 1], c="red", marker="X", s=120, label="Medoids")
    axes[1].set_title(f"K-Medoids Cosine (Silhouette={sil_kmed:.3f})")
    axes[1].legend()
    plt.tight_layout()
    plt.show()


ve_bieu_do_phan_cum(X_cluster, X_red_cluster, km_labels, kmed_labels, medoids, sil_km, sil_kmed)
"""

    stdout3 = f"Hoàn tất trực quan hóa {k} cụm văn bản trên không gian 2D."
    cells = [
        CellSpec(markdown="Đọc dữ liệu, vector hóa và trích xuất chủ đề", code=code1, stdout=stdout1),
        CellSpec(markdown="Phân cụm văn bản bằng K-Means và K-Medoids (Cosine)", code=code2, stdout=stdout2),
        CellSpec(markdown="Trực quan hóa kết quả phân cụm trên không gian 2D", code=code3, stdout=stdout3, images_b64=[img_b64]),
    ]
    return TaskResult(
        default_heading="Gom nhóm văn bản & Trích xuất chủ đề",
        task_type="clustering",
        summary_text=f"{stdout1}\n\n{'=' * 55}\n{stdout2}",
        cells=cells,
        preview_pngs=[png_bytes],
        export_df=out_df,
        imports=imports,
    )


# =============================================================================
# 5. NER (LABEL STUDIO <-> SPACY), POS TAGGING & MINIMUM EDIT DISTANCE
# =============================================================================

def inspect_label_studio_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("File JSON không phải dạng danh sách tác vụ của Label Studio.")
    lbls = set()
    for item in data:
        for ann in item.get("annotations", []):
            for res in ann.get("result", []):
                if res.get("type") == "labels":
                    for l in res.get("value", {}).get("labels", []):
                        if l != "O":
                            lbls.add(l)
    return {
        "count": len(data),
        "labels": sorted(lbls),
        "summary": f"Đã nạp {len(data)} mẫu từ Label Studio | Các nhãn thực thể (đã bỏ 'O'): {', '.join(sorted(lbls)) or 'Không có'}",
    }


def convert_text_to_label_studio_payload(text: str) -> list[dict[str, str]]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return [{"text": s} for s in sents]


def run_ner_spacy(
    ann_path: str,
    test_sentences_raw: str,
    epochs: int = 20,
    use_relative_path: bool = True,
) -> TaskResult:
    if not ann_path or not os.path.exists(ann_path):
        raise ValueError("Vui lòng chọn file annotation.json xuất từ Label Studio.")

    import pandas as pd
    import spacy
    from spacy.training import Example
    from spacy.util import compounding, minibatch

    with open(ann_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    spacy_data = []
    for item in raw_data:
        text = item.get("data", {}).get("text", "")
        if not text:
            continue
        anns = item.get("annotations", [])
        if not anns:
            continue
        ents = []
        for res in anns[0].get("result", []):
            if res.get("type") == "labels":
                val = res.get("value", {})
                lbls = val.get("labels", [])
                if lbls and lbls[0] != "O":
                    ents.append((int(val["start"]), int(val["end"]), lbls[0]))
        spacy_data.append((text, {"entities": ents}))

    if not spacy_data:
        raise ValueError("Không trích xuất được mẫu thực thể hợp lệ nào từ file JSON.")

    nlp = spacy.blank("vi")
    ner = nlp.add_pipe("ner")
    for _, ann in spacy_data:
        for _, _, lbl in ann["entities"]:
            ner.add_label(lbl)

    optimizer = nlp.begin_training()
    lines = [f"Đã nạp {len(spacy_data)} mẫu từ Label Studio (đã loại bỏ nhãn 'O'). Bắt đầu huấn luyện {epochs} epochs:"]
    for ep in range(epochs):
        losses: dict[str, float] = {}
        for batch in minibatch(spacy_data, size=compounding(1.0, 4.0, 1.5)):
            for txt, ann in batch:
                doc = nlp.make_doc(txt)
                try:
                    ex = Example.from_dict(doc, ann)
                    nlp.update([ex], sgd=optimizer, drop=0.2, losses=losses)
                except Exception:
                    continue
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            lines.append(f"  Epoch {ep+1:02d}/{epochs} | Loss NER: {losses.get('ner', 0.0):.4f}")

    test_sents = [s.strip() for s in test_sentences_raw.splitlines() if s.strip()]
    lines.append("\n=== KẾT QUẢ NHẬN DIỆN THỰC THỂ (NER) TRÊN CÂU TEST ===")
    export_rows = []
    for s in test_sents:
        doc = nlp(s)
        ents_found = [(ent.text, ent.label_) for ent in doc.ents]
        lines.append(f"  Câu: {s}")
        if ents_found:
            for et, el in ents_found:
                lines.append(f"    -> {et:<25} : {el}")
        else:
            lines.append("    -> (Chưa nhận diện được thực thể nào — cần thêm dữ liệu huấn luyện)")
        export_rows.append({"Câu": s, "Thực thể": "; ".join(f"{et} ({el})" for et, el in ents_found)})

    stdout = "\n".join(lines)
    fp_code = _path_for_code(ann_path, use_relative_path)
    imports = [
        "import json",
        "import spacy",
        "from spacy.training import Example",
        "from spacy.util import minibatch, compounding",
    ]

    split_idx = lines.index("\n=== KẾT QUẢ NHẬN DIỆN THỰC THỂ (NER) TRÊN CÂU TEST ===")
    stdout_ner_1 = f"Đã nạp {len(spacy_data)} mẫu huấn luyện từ Label Studio (đã loại bỏ nhãn 'O')."
    stdout_ner_2 = "\n".join(lines[:split_idx])
    stdout_ner_3 = "\n".join(lines[split_idx:]).strip()

    code_ner_1 = f"""def doc_json_label_studio(duong_dan: str) -> list[tuple[str, dict]]:
    \"\"\"Đọc file JSON xuất từ Label Studio và lọc bỏ nhãn 'O'.\"\"\"
    with open(duong_dan, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    spacy_data = []
    for item in raw_data:
        text = item.get("data", {{}}).get("text", "")
        anns = item.get("annotations", [])
        if not text or not anns:
            continue
        entities = []
        for res in anns[0].get("result", []):
            if res.get("type") == "labels":
                val = res.get("value", {{}})
                lbls = val.get("labels", [])
                if lbls and lbls[0] != "O":
                    entities.append((int(val["start"]), int(val["end"]), lbls[0]))
        spacy_data.append((text, {{"entities": entities}}))
    return spacy_data


spacy_data = doc_json_label_studio(r"{fp_code}")
print(f"Đã nạp {{len(spacy_data)}} mẫu huấn luyện từ Label Studio.")
"""

    code_ner_2 = f"""def huan_luyen_ner_tieng_viet(spacy_data: list[tuple[str, dict]], epochs: int = {epochs}):
    \"\"\"Khởi tạo mô hình spaCy tiếng Việt trống và huấn luyện pipe NER.\"\"\"
    nlp_model = spacy.blank("vi")
    ner = nlp_model.add_pipe("ner")
    for _, ann in spacy_data:
        for _, _, lbl in ann["entities"]:
            ner.add_label(lbl)

    optimizer = nlp_model.begin_training()
    for epoch in range(epochs):
        losses = {{}}
        for batch in minibatch(spacy_data, size=compounding(1.0, 4.0, 1.5)):
            for txt, ann in batch:
                doc = nlp_model.make_doc(txt)
                try:
                    nlp_model.update([Example.from_dict(doc, ann)], sgd=optimizer, drop=0.2, losses=losses)
                except Exception:
                    continue
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            print(f"Epoch {{epoch+1:02d}}/{{epochs}} | Loss NER: {{losses.get('ner', 0.0):.4f}}")
    return nlp_model


nlp_ner = huan_luyen_ner_tieng_viet(spacy_data, epochs={epochs})
"""

    code_ner_3 = f"""def du_bao_thuc_the(nlp_model, ds_cau_test: list[str]) -> None:
    \"\"\"Chạy mô hình NER đã huấn luyện trên các câu kiểm thử.\"\"\"
    for cau in ds_cau_test:
        doc = nlp_model(cau)
        print("\\nCâu:", cau)
        if doc.ents:
            for ent in doc.ents:
                print(f"  -> {{ent.text:<25}} : {{ent.label_}}")
        else:
            print("  -> (Không tìm thấy thực thể nào)")


ds_cau_test = {test_sents}
du_bao_thuc_the(nlp_ner, ds_cau_test)
"""

    return TaskResult(
        default_heading="Nhận diện thực thể tên riêng (NER với spaCy)",
        task_type="ner_spacy",
        summary_text=stdout,
        cells=[
            CellSpec(markdown="Đọc dữ liệu gán nhãn từ Label Studio JSON", code=code_ner_1, stdout=stdout_ner_1),
            CellSpec(markdown="Huấn luyện mô hình NER tiếng Việt với spaCy", code=code_ner_2, stdout=stdout_ner_2),
            CellSpec(markdown="Kiểm thử nhận diện thực thể trên câu mới", code=code_ner_3, stdout=stdout_ner_3),
        ],
        export_df=pd.DataFrame(export_rows),
        imports=imports,
    )


def run_pos_tagging(text: str) -> TaskResult:
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Vui lòng nhập câu tiếng Việt để gán nhãn từ loại.")

    import pandas as pd
    from pyvi import ViPosTagger, ViTokenizer

    tok_str = ViTokenizer.tokenize(clean_text)
    words, tags = ViPosTagger.postagging(tok_str)

    lines = [f"Văn bản gốc: {clean_text}\n", f"{'Từ':<22} {'Nhãn POS':<10} {'Giải thích'}", "-" * 55]
    rows = []
    for w, t in zip(words, tags):
        desc = POS_TAG_DESCRIPTIONS.get(t, "Khác")
        lines.append(f"{w:<22} {t:<10} {desc}")
        rows.append({"Từ": w, "Nhãn POS": t, "Giải thích": desc})
    stdout = "\n".join(lines)

    imports = ["import pandas as pd", "from pyvi import ViTokenizer, ViPosTagger"]
    code_pos_1 = f"""MO_TA_NHAN_POS = {POS_TAG_DESCRIPTIONS!r}


def gan_nhan_tu_loai(van_ban: str) -> pd.DataFrame:
    \"\"\"Tách từ ghép và gán nhãn từ loại tiếng Việt bằng PyVi.\"\"\"
    van_ban_tok = ViTokenizer.tokenize(van_ban)
    ds_tu, ds_nhan = ViPosTagger.postagging(van_ban_tok)
    bang = [
        {{"Từ": tu, "Nhãn POS": nhan, "Giải thích": MO_TA_NHAN_POS.get(nhan, "Khác")}}
        for tu, nhan in zip(ds_tu, ds_nhan)
    ]
    return pd.DataFrame(bang)
"""

    code_pos_2 = f"""van_ban_pos = {repr(clean_text)}
df_pos = gan_nhan_tu_loai(van_ban_pos)
print(df_pos.to_string(index=False))
"""

    return TaskResult(
        default_heading="Gán nhãn từ loại tiếng Việt (POS Tagging)",
        task_type="pos_tagging",
        summary_text=stdout,
        cells=[
            CellSpec(markdown="Xây dựng hàm gán nhãn từ loại tiếng Việt (PyVi)", code=code_pos_1, stdout="Đã định nghĩa hàm gan_nhan_tu_loai()."),
            CellSpec(markdown="Thực thi và hiển thị bảng kết quả POS Tagging", code=code_pos_2, stdout=stdout),
        ],
        export_df=pd.DataFrame(rows),
        imports=imports,
    )


def run_med(s1: str, s2: str, sub_cost: int = 1) -> TaskResult:
    n, m = len(s1), len(s2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else sub_cost
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    # Backtrack operations
    ops: list[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if s1[i - 1] == s2[j - 1] else sub_cost
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    ops.append(f"Giữ '{s1[i - 1]}'")
                else:
                    ops.append(f"Thay '{s1[i - 1]}' -> '{s2[j - 1]}' (+{sub_cost})")
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(f"Xóa '{s1[i - 1]}' (+1)")
            i -= 1
        else:
            ops.append(f"Chèn '{s2[j - 1]}' (+1)")
            j -= 1
    ops.reverse()

    header = "      " + " ".join(f"{ch:>3}" for ch in ("#" + s2))
    lines = [
        f"Minimum Edit Distance('{s1}' -> '{s2}', chi phí thay thế = {sub_cost}) = {dp[n][m]}\n",
        header,
        "-" * len(header),
    ]
    for ri, ch in enumerate("#" + s1):
        row_str = " ".join(f"{val:>3}" for val in dp[ri])
        lines.append(f"  {ch:>2} | {row_str}")
    lines.append("\nCác bước biến đổi tối ưu:")
    for idx, op in enumerate(ops, 1):
        lines.append(f"  {idx}. {op}")
    stdout = "\n".join(lines)

    code_med_1 = f"""def tinh_med_va_truy_vet(s1: str, s2: str, sub_cost: int = {sub_cost}):
    \"\"\"Tính Minimum Edit Distance bằng quy hoạch động và truy vết phép biến đổi.\"\"\"
    n, m = len(s1), len(s2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else sub_cost
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    buoc_bien_doi = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if s1[i - 1] == s2[j - 1] else sub_cost
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                buoc_bien_doi.append(f"Giữ '{{s1[i - 1]}}'" if cost == 0 else f"Thay '{{s1[i - 1]}}' -> '{{s2[j - 1]}}' (+{{sub_cost}})")
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            buoc_bien_doi.append(f"Xóa '{{s1[i - 1]}}' (+1)")
            i -= 1
        else:
            buoc_bien_doi.append(f"Chèn '{{s2[j - 1]}}' (+1)")
            j -= 1
    buoc_bien_doi.reverse()
    return dp[n][m], dp, buoc_bien_doi
"""

    code_med_2 = f"""def in_bang_quy_hoach_dong(s1: str, s2: str, dp: list[list[int]], dist: int, buoc_bien_doi: list[str]) -> None:
    \"\"\"In bảng quy hoạch động MED và các bước biến đổi tối ưu.\"\"\"
    print(f"Minimum Edit Distance('{{s1}}' -> '{{s2}}', sub_cost={sub_cost}) = {{dist}}\\n")
    header = "      " + " ".join(f"{{ch:>3}}" for ch in ("#" + s2))
    print(header)
    print("-" * len(header))
    for ri, ch in enumerate("#" + s1):
        print(f"  {{ch:>2}} | " + " ".join(f"{{val:>3}}" for val in dp[ri]))
    print("\\nCác bước biến đổi tối ưu:")
    for idx, buoc in enumerate(buoc_bien_doi, 1):
        print(f"  {{idx}}. {{buoc}}")


s1_med, s2_med = {repr(s1)}, {repr(s2)}
dist_med, dp_med, ops_med = tinh_med_va_truy_vet(s1_med, s2_med, sub_cost={sub_cost})
in_bang_quy_hoach_dong(s1_med, s2_med, dp_med, dist_med, ops_med)
"""

    return TaskResult(
        default_heading=f"Tính Minimum Edit Distance ('{s1}' -> '{s2}')",
        task_type="med",
        summary_text=stdout,
        cells=[
            CellSpec(markdown="Xây dựng hàm tính Minimum Edit Distance và truy vết", code=code_med_1, stdout="Đã định nghĩa hàm tinh_med_va_truy_vet()."),
            CellSpec(markdown="Tính toán và hiển thị bảng quy hoạch động MED", code=code_med_2, stdout=stdout),
        ],
        imports=[],
    )
