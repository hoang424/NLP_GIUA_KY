# NLP Giữa Kỳ — Xử lý Ngôn ngữ Tự nhiên (`INF509076` - UEH)

Kho lưu trữ tài liệu học phần và bộ công cụ ôn/thi thực hành giữa kỳ **100% Offline** cho môn **Xử lý Ngôn ngữ Tự nhiên (`INF509076`)**.

## Cấu trúc thư mục

- `BUOI 1` → `BUOI 7`, `TLTK`: Toàn bộ slide, lab, notebook mẫu và dữ liệu học phần.
- `nlp_midterm_kit/`: Bộ công cụ hỗ trợ làm bài thi trên máy (không cần internet):
  - **Chạy ngay không cần cài Python hay thư viện:** mở [nlp_midterm_kit/Tro_Ly_NLP/Tro_Ly_NLP.exe](nlp_midterm_kit/Tro_Ly_NLP/Tro_Ly_NLP.exe).
  - **Tài liệu & Notebook ôn tập:**
    - `nlp_midterm_kit/Ly_Thuyet_NLP_Chi_Tiet_B1_B7.md`
    - `nlp_midterm_kit/NLP_Midterm_Master_Notebook.ipynb`
  - **Mã nguồn ứng dụng & đóng gói:** `nlp_midterm_kit/app/`, `main.py`, `run_app.bat`, `build_exe.bat`.

## Lưu ý khi mang vào phòng máy

- Copy **toàn bộ thư mục** `nlp_midterm_kit/Tro_Ly_NLP/` (bao gồm thư mục `_internal/` đi kèm) ra ổ cứng máy thi rồi chạy `Tro_Ly_NLP.exe`.
- Ứng dụng hỗ trợ đầy đủ: Tách từ tiếng Việt (`PyVi`), Regex, WordCloud, Phân lớp văn bản (`BoW`/`TF-IDF`, `Naïve Bayes`, `KNN`, `MaxEnt`, `SVM`, `K-Fold`), `Turney SO-PMI`, `Self-Training`, `Label Spreading`, Phân cụm (`LSA`/`LDA`, `K-Means`, `K-Medoids`), `spaCy NER`, `POS Tagging`, `MED`, và gộp tất cả vào **1 file `.ipynb`** có sẵn bảng kết quả + biểu đồ nhúng.
