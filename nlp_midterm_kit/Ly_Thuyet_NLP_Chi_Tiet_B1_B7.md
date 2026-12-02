# TÀI LIỆU LÝ THUYẾT CHI TIẾT MÔN XỬ LÝ NGÔN NGỮ TỰ NHIÊN (INF509076)
> **Giảng viên:** TS. Đặng Ngọc Hoàng Thành (UEH)  
> **Phạm vi:** Buổi 1 → Buổi 7 + Toàn bộ thuật toán thực hành & ví dụ tính tay trọng tâm thi giữa kỳ.

---

## MỤC LỤC
1. [Buổi 1: Tiền xử lý văn bản tiếng Việt & Regular Expression](#1-buổi-1-tiền-xử-lý-văn-bản-tiếng-việt--regular-expression)
2. [Buổi 2: Minimum Edit Distance (MED) & Mô hình ngôn ngữ N-gram](#2-buổi-2-minimum-edit-distance-med--mô-hình-ngôn-ngữ-n-gram)
3. [Buổi 3: Phân lớp văn bản với Naïve Bayes & Sentiment Analysis (Turney SO-PMI, Semi-supervised)](#3-buổi-3-phân-lớp-văn-bản-với-naïve-bayes--sentiment-analysis)
4. [Buổi 4: Maximum Entropy (Logistic Regression), SVM & KNN Cosine](#4-buổi-4-maximum-entropy-logistic-regression-svm--knn-cosine)
5. [Buổi 5: Trích xuất thông tin (IE), NER (BIO, Label Studio, spaCy) & Relation Extraction](#5-buổi-5-trích-xuất-thông-tin-ie-ner--relation-extraction)
6. [Buổi 6: POS Tagging, HMM + Thuật toán Viterbi & Phân tích cú pháp (Parsing)](#6-buổi-6-pos-tagging-hmm--thuật-toán-viterbi--phân-tích-cú-pháp)
7. [Buổi 7: Ngữ nghĩa học (Semantics), BoW, TF-IDF, LSA, LDA & Phân cụm (K-Means, K-Medoids)](#7-buổi-7-ngữ-nghĩa-học-bow-tf-idf-lsa-lda--phân-cụm)
8. [Bảng tổng hợp Độ đo đánh giá & Chiến lược chọn thuật toán](#8-bảng-tổng-hợp-độ-đo-đánh-giá--chiến-lược-chọn-thuật-toán)

---

## 1. Buổi 1: Tiền xử lý văn bản tiếng Việt & Regular Expression

### 1.1. Quy trình tiền xử lý chuẩn trong NLP tiếng Việt
1. **Làm sạch cơ bản:** chuẩn hóa chữ thường (`lower()`), xóa HTML/URL/emoji/khoảng trắng thừa.
2. **Tách câu (Sentence Tokenization):** dựa trên dấu `.`, `!`, `?` (lưu ý viết tắt như `TS.`, `TP.HCM`, `v.v.`).
3. **Tách từ (Word Segmentation / Tokenization):**
   * Tiếng Anh tách theo khoảng trắng là tạm ổn, nhưng **tiếng Việt có từ ghép đa âm tiết** (VD: `học sinh`, `trí tuệ nhân tạo`, `xử lý ngôn ngữ tự nhiên`).
   * **Thư viện:**
     * `pyvi`: `ViTokenizer.tokenize("Học sinh đi học")` → `"Học_sinh đi học"` *(tự nối từ ghép bằng `_`, rất tiện đưa thẳng vào `CountVectorizer`/`TfidfVectorizer`, chạy 100% offline không tải model mạng)*.
     * `underthesea`: `word_tokenize("Học sinh đi học", format="text")` → `"Học_sinh đi học"`. *(Cảnh báo: nếu quên `format="text"`, hàm trả về list `["Học sinh", "đi", "học"]`, nối lại bằng dấu cách sẽ bị mất ranh giới từ ghép!).*
4. **Lọc Stopwords & Nhiễu:** bỏ từ chức năng (`là`, `của`, `và`, `những`, `các`, ...), bỏ số, dấu câu, từ quá ngắn (`len(w) <= 2` hoặc `<= 3` tùy đề).
5. **Lọc từ đặc trưng (Feature Selection kiểu thầy Thành):**
   * Loại bỏ các từ xuất hiện chung ở **tất cả** các lớp bằng phép giao tập hợp (`set.intersection`).
   * Hoặc chỉ giữ **từ ghép** (`"_" in w` hoặc `" " in w`), **tên riêng** (`w[0].isupper()`), **từ viết tắt** (`w.isupper()`).

### 1.2. Bảng tra cứu nhanh Regular Expression (`re` trong Python)

| Ký hiệu | Ý nghĩa | Ví dụ khớp |
| :--- | :--- | :--- |
| `.` | Bất kỳ 1 ký tự nào (trừ `\n`) | `a.c` khớp `abc`, `a1c` |
| `^` / `$` | Đầu chuỗi / Cuối chuỗi | `^Tiếng` khớp chuỗi bắt đầu bằng `Tiếng` |
| `*` / `+` / `?` | 0 hoặc nhiều / 1 hoặc nhiều / 0 hoặc 1 lần | `a+` khớp `a`, `aaa` |
| `{m,n}` | Lặp từ `m` đến `n` lần | `\d{4}` khớp năm `2025` |
| `\d` / `\w` / `\s` | Chữ số / Ký tự chữ-số-`_` (kể cả tiếng Việt Unicode) / Khoảng trắng | `\w+` khớp `"Việt_Nam"` |
| `[^\w\s]` | Dấu câu / ký tự đặc biệt | Dùng với `re.sub(r'[^\w\s]', '', text)` để xóa dấu câu |
| `.*` vs `.*?` | Khớp tham lam (greedy) vs khớp ngắn nhất (non-greedy) | `tiếng việt.*?là` |
| `re.IGNORECASE` (`re.I`) | Không phân biệt chữ hoa/thường | `re.search(r"tiếng việt.*là", sent, re.IGNORECASE)` |

> **Bẫy thi đề UEH 2024:** Khi đề yêu cầu *"liệt kê câu có cấu trúc 'tiếng việt...là...' không phân biệt hoa/thường"*, dùng `re.search(r"tiếng\s+việt.*\blà\b", sent, flags=re.IGNORECASE)` để tránh khớp nhầm chữ `"làm"` hay `"làng"`.

---

## 2. Buổi 2: Minimum Edit Distance (MED) & Mô hình ngôn ngữ N-gram

### 2.1. Minimum Edit Distance (Khoảng cách Levenshtein)
* **Định nghĩa:** Số phép biến đổi ít nhất để biến chuỗi nguồn $X$ (độ dài $n$) thành chuỗi đích $Y$ (độ dài $m$) bằng 3 phép toán:
  * **Insert (Chèn):** chi phí = $1$
  * **Delete (Xóa):** chi phí = $1$
  * **Substitute (Thay thế):** chi phí = $0$ nếu $X[i] = Y[j]$; chi phí = $1$ *(chuẩn Levenshtein)* hoặc $2$ *(chuẩn Jurafsky trong slide thầy Thành)*. **Khi làm bài phải đọc kỹ đề cho chi phí thay thế là 1 hay 2!**
* **Công thức Quy hoạch động:**
  * Khởi tạo: $D(i, 0) = i$ (với $0 \le i \le n$), $D(0, j) = j$ (với $0 \le j \le m$).
  * Truy hồi:
    $$D(i, j) = \min \begin{cases} D(i-1, j) + 1 & \text{(Delete)} \\ D(i, j-1) + 1 & \text{(Insert)} \\ D(i-1, j-1) + \text{cost}(X[i], Y[j]) & \text{(Substitute/Match)} \end{cases}$$

#### Ví dụ tính tay MED
Tính khoảng cách chỉnh sửa giữa $X = \text{"cat"}$ và $Y = \text{"cut"}$ (và giữa `"cat"` → `"cart"`), xét cả hai quy ước chi phí thay thế:
* **Trường hợp 1: Levenshtein chuẩn ($\text{sub\_cost} = 1$)** cho $X = \text{"cat"}$, $Y = \text{"cuts"}$:

| | `#` | `c` | `u` | `t` | `s` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`#`** | **0** | 1 | 2 | 3 | 4 |
| **`c`** | 1 | **0** | 1 | 2 | 3 |
| **`a`** | 2 | 1 | **1** | 2 | 3 |
| **`t`** | 3 | 2 | 2 | **1** | **2** |

  * Giải thích ô $(a, u)$: $\min(D(c,u)+1=2,\; D(a,c)+1=2,\; D(c,c)+1=1) = 1$ (thay `a` → `u`).
  * Kết quả $D(3, 4) = 2$ (1 thay thế `a→u`, 1 chèn `s`).
* **Trường hợp 2: Quy ước Jurafsky ($\text{sub\_cost} = 2$):**
  * Ô $(a, u) = \min(1+1, 1+1, 0+2) = 2$ → Kết quả $D(3, 4) = 3$.

### 2.2. Mô hình ngôn ngữ N-gram & Laplace Smoothing
* **Giả định Markov:** Xác suất từ hiện tại chỉ phụ thuộc vào $N-1$ từ đứng ngay trước nó:
  * **Unigram ($N=1$):** $P(w_1 \dots w_k) = \prod_{i=1}^k P(w_i)$
  * **Bigram ($N=2$):** $P(w_i \mid w_{i-1}) = \frac{C(w_{i-1}, w_i)}{C(w_{i-1})}$
  * **Trigram ($N=3$):** $P(w_i \mid w_{i-2}, w_{i-1}) = \frac{C(w_{i-2}, w_{i-1}, w_i)}{C(w_{i-2}, w_{i-1})}$
* **Laplace Smoothing (Add-1):** Tránh xác suất bằng $0$ khi gặp N-gram chưa thấy trong tập huấn luyện ($V = |V|$ là kích thước từ vựng):
  $$P_{\text{Laplace}}(w_i \mid w_{i-1}) = \frac{C(w_{i-1}, w_i) + 1}{C(w_{i-1}) + |V|}$$
* **Perplexity (Độ hỗn loạn — càng nhỏ mô hình càng tốt):**
  $$\text{PP}(W) = P(w_1 w_2 \dots w_N)^{-1/N} = \sqrt[N]{\prod_{i=1}^N \frac{1}{P(w_i \mid w_{i-1})}}$$

#### Ví dụ tính tay Bigram + Add-1 Smoothing
Corpus gồm 2 câu (có thẻ đầu/cuối `<s>`, `</s>`):
1. `<s> tôi học NLP </s>`
2. `<s> tôi thích học </s>`

Tập từ vựng $V = \{\text{<s>}, \text{</s>}, \text{tôi}, \text{học}, \text{NLP}, \text{thích}\} \Rightarrow |V| = 6$.
* $C(\text{<s>}) = 2,\; C(\text{tôi}) = 2,\; C(\text{học}) = 2$.
* Không smoothing: $P(\text{học} \mid \text{tôi}) = \frac{C(\text{tôi}, \text{học})}{C(\text{tôi})} = \frac{1}{2} = 0.5$; $P(\text{NLP} \mid \text{thích}) = 0$.
* Có Add-1 smoothing:
  * $P_{\text{Laplace}}(\text{học} \mid \text{tôi}) = \frac{1 + 1}{2 + 6} = \frac{2}{8} = 0.25$.
  * $P_{\text{Laplace}}(\text{NLP} \mid \text{thích}) = \frac{0 + 1}{1 + 6} = \frac{1}{7} \approx 0.1429$.

---

## 3. Buổi 3: Phân lớp văn bản với Naïve Bayes & Sentiment Analysis

### 3.1. Multinomial Naïve Bayes (MNB)
* **Giả định "ngây thơ" (Naïve):** Các từ trong văn bản $d = (w_1, w_2, \dots, w_n)$ độc lập có điều kiện với nhau khi biết lớp $c$.
* **Công thức phân lớp (dùng log để tránh tràn số dưới / underflow):**
  $$\hat{c} = \arg\max_{c \in C} \left[ \log P(c) + \sum_{i=1}^n \log P(w_i \mid c) \right]$$
* **Ước lượng tham số với Laplace Smoothing ($\alpha = 1$):**
  $$P(c) = \frac{N_c}{N}, \qquad P(w \mid c) = \frac{\text{count}(w, c) + 1}{\sum_{w' \in V} \text{count}(w', c) + |V|}$$

#### Ví dụ tính tay Naïve Bayes
Tập train gồm 4 câu (2 lớp `Pos`, `Neg`):
* `Pos`: `"phim hay tuyệt"` (3 từ), `"diễn xuất hay"` (3 từ) → tổng số từ lớp Pos = $6$.
* `Neg`: `"phim dở tệ"` (3 từ), `"kịch bản dở"` (3 từ) → tổng số từ lớp Neg = $6$.
* Tập từ vựng duy nhất $V = \{\text{phim}, \text{hay}, \text{tuyệt}, \text{diễn}, \text{xuất}, \text{dở}, \text{tệ}, \text{kịch}, \text{bản}\} \Rightarrow |V| = 9$.
* Dự đoán câu mới: $d = \text{"phim hay"}$:
  * $P(\text{Pos}) = 2/4 = 0.5$, $P(\text{Neg}) = 2/4 = 0.5$.
  * Với `Pos`:
    $$P(\text{phim} \mid \text{Pos}) = \frac{1+1}{6+9} = \frac{2}{15}, \quad P(\text{hay} \mid \text{Pos}) = \frac{2+1}{6+9} = \frac{3}{15}$$
    $$\text{Score}(\text{Pos}) = 0.5 \times \frac{2}{15} \times \frac{3}{15} = \frac{3}{225} = 0.0133$$
  * Với `Neg`:
    $$P(\text{phim} \mid \text{Neg}) = \frac{1+1}{6+9} = \frac{2}{15}, \quad P(\text{hay} \mid \text{Neg}) = \frac{0+1}{6+9} = \frac{1}{15}$$
    $$\text{Score}(\text{Neg}) = 0.5 \times \frac{2}{15} \times \frac{1}{15} = \frac{1}{225} = 0.0044$$
  * Kết luận: $\text{Score}(\text{Pos}) > \text{Score}(\text{Neg}) \Rightarrow$ dự đoán **`Pos`**.

### 3.2. Sentiment Analysis nâng cao (Theo bài tập nhóm lớp bạn)
1. **Semi-supervised Learning (Học bán giám sát):**
   * Dùng khi có rất ít dữ liệu gán nhãn (VD: 10 `pos` + 10 `neg`) và nhiều dữ liệu chưa gán nhãn (VD: 180 bình luận).
   * **Self-Training (`SelfTrainingClassifier`):** Huấn luyện mô hình cơ sở (Logistic / Naive Bayes) trên tập có nhãn → dự đoán trên tập chưa gán nhãn → lấy các mẫu có độ tự tin vượt ngưỡng (`threshold`, VD `0.75`) gộp vào tập train → lặp lại.
   * **Label Spreading (`LabelSpreading`):** Xây đồ thị tương đồng giữa các vector văn bản và lan truyền nhãn từ các nút đã gán sang nút lân cận.
2. **Thuật toán Turney (SO-PMI — Semantic Orientation via Pointwise Mutual Information):**
   * Chọn 2 từ hạt giống đại diện: $p = \text{"excellent"}$ (hoặc `"tốt"`) và $n = \text{"poor"}$ (hoặc `"xấu"`).
   * Công thức PMI giữa 2 từ $w_1, w_2$:
     $$\text{PMI}(w_1, w_2) = \log_2 \frac{P(w_1, w_2)}{P(w_1)P(w_2)}$$
   * **Định hướng ngữ nghĩa (Semantic Orientation)** của cụm từ/từ $w$:
     $$\text{SO}(w) = \text{PMI}(w, p) - \text{PMI}(w, n) = \log_2 \frac{\text{hits}(w \text{ NEAR } p) \cdot \text{hits}(n)}{\text{hits}(w \text{ NEAR } n) \cdot \text{hits}(p)}$$
     *(Thực tế cộng thêm hằng số làm trơn $\epsilon = 0.01$ hoặc $1$ vào các lượt đếm để tránh chia cho 0 hoặc $\log_2(0)$).*
   * Điểm cảm xúc của cả bình luận = trung bình $\text{SO}(w)$ của các từ/cụm từ trích xuất trong bình luận: $> 0 \Rightarrow$ Tích cực, $< 0 \Rightarrow$ Tiêu cực.

#### Ví dụ tính tay Turney SO-PMI
Giả sử trong tập 200 bình luận (làm trơn $+1$):
* $\text{hits}(\text{"tốt"}) = 40$, $\text{hits}(\text{"xấu"}) = 20$.
* Xét từ $w = \text{"hữu\_ích"}$: xuất hiện cùng `"tốt"` 15 lần, cùng `"xấu"` 1 lần.
$$\text{SO}(\text{"hữu\_ích"}) = \log_2 \frac{(15 + 1) \times (20 + 1)}{(1 + 1) \times (40 + 1)} = \log_2 \frac{16 \times 21}{2 \times 41} = \log_2 \frac{336}{82} = \log_2(4.0976) \approx +2.035 > 0 \Rightarrow \text{Tích cực}$$

---

## 4. Buổi 4: Maximum Entropy (Logistic Regression), SVM & KNN Cosine

### 4.1. Maximum Entropy (MaxEnt / Logistic Regression)
* **Khác biệt cốt lõi so với Naïve Bayes:**
  * Naïve Bayes là mô hình **sinh (Generative)** — giả định các từ độc lập nhau.
  * MaxEnt / Logistic Regression là mô hình **phân biệt (Discriminative)** — học trực tiếp $P(c \mid d)$ mà **không cần giả định độc lập giữa các từ** (rất mạnh khi văn bản có nhiều cụm từ tương quan).
* **Nguyên tắc Entropy tối đa:** Chọn phân phối xác suất có entropy lớn nhất (ít thiên kiến nhất) trong số các phân phối thỏa mãn ràng buộc đặc trưng từ tập train.
* **Công thức Softmax / Multinomial Logistic Regression:**
  $$P(c \mid d) = \frac{\exp\left(\sum_i \lambda_{c,i} f_i(c, d)\right)}{\sum_{c' \in C} \exp\left(\sum_i \lambda_{c',i} f_i(c', d)\right)}$$

### 4.2. Support Vector Machine (SVM) & KNN với khoảng cách Cosine
* **SVM (`SVC` / `LinearSVC`):** Tìm siêu phẳng (hyperplane) có **lề (margin) lớn nhất** tách biệt các lớp trong không gian đặc trưng nhiều chiều (TF-IDF). Rất mạnh cho dữ liệu thưa (sparse high-dimensional text).
* **KNN với khoảng cách Cosine (`KNeighborsClassifier(n_neighbors=5, metric='cosine')`):**
  * Vì hai văn bản có độ dài khác nhau nhưng cùng chủ đề sẽ có vector cùng hướng (góc nhỏ), nên trong NLP dùng **Cosine Distance** tốt hơn nhiều so với khoảng cách Euclidean:
    $$\text{cos\_sim}(\vec{u}, \vec{v}) = \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\| \|\vec{v}\|}, \qquad \text{cos\_dist}(\vec{u}, \vec{v}) = 1 - \text{cos\_sim}(\vec{u}, \vec{v})$$

---

## 5. Buổi 5: Trích xuất thông tin (IE), NER & Relation Extraction

### 5.1. Named Entity Recognition (NER)
* **Mục tiêu:** Nhận diện và phân loại thực thể định danh trong văn bản: `PER` (Người), `ORG` (Tổ chức), `LOC` (Địa điểm), `MISC` / `OTHER` (Khác).
* **Chuẩn gán nhãn chuỗi BIO (Begin – Inside – Outside):**
  * `B-ORG`: từ bắt đầu thực thể `ORG`.
  * `I-ORG`: các từ tiếp theo bên trong cùng thực thể `ORG`.
  * `O`: không thuộc thực thể nào.
  * *Ví dụ:* `"Tôi/O học/O tại/O Đại/B-ORG học/I-ORG UEH/I-ORG ở/O TP.HCM/B-LOC"`.
* **Quy trình Label Studio → spaCy (đúng file `BUOI 5/NER/spacy.ipynb` của thầy):**
  1. Tách câu tiếng Việt → tạo JSON import Label Studio: `[{"text": "Câu 1."}, {"text": "Câu 2."}]`.
  2. Gán nhãn trong Label Studio → Export ra `annotation.json`.
  3. Chuyển đổi sang định dạng spaCy `(text, {"entities": [(start, end, label), ...]})` và **lọc bỏ nhãn `"O"`** (`if label != "O"`).
  4. Khởi tạo `nlp = spacy.blank("vi")`, thêm pipe `"ner"`, gọi `ner.add_label(lbl)`, chạy vòng lặp `nlp.update([Example.from_dict(doc, ann)], ...)`.

### 5.2. Relation Extraction (Trích xuất quan hệ)
* **Mục tiêu:** Tìm bộ ba `(Entity1, Relation, Entity2)` (VD: `(Đại học UEH, located_in, TP.HCM)`).
* **Các hướng tiếp cận:**
  1. *Hand-written patterns (Hearst patterns / Regex):* chính xác cao nhưng độ phủ (Recall) thấp.
  2. *Supervised classification:* phân loại cặp thực thể trong câu dựa trên đặc trưng từ ở giữa, POS tag, đường đi trên cây phụ thuộc (dependency path).
  3. *Semi-supervised (Bootstrapping / Snowball)* và *Distant Supervision* (dùng cơ sở tri thức sẵn có để tự động gán nhãn tập lớn).

---

## 6. Buổi 6: POS Tagging, HMM & Thuật toán Viterbi, Phân tích cú pháp

### 6.1. POS Tagging (Gán nhãn từ loại) & HMM
* **Bài toán:** Tìm chuỗi nhãn từ loại $\hat{T} = (t_1, \dots, t_n)$ có xác suất cao nhất cho chuỗi từ $W = (w_1, \dots, w_n)$:
  $$\hat{T} = \arg\max_T \prod_{i=1}^n \underbrace{P(w_i \mid t_i)}_{\text{Emission}} \times \underbrace{P(t_i \mid t_{i-1})}_{\text{Transition}}$$
* **Thuật toán Viterbi (Quy hoạch động tìm chuỗi nhãn tối ưu):**
  * Độ phức tạp: $O(N \cdot |T|^2)$ thay vì duyệt vét cạn $|T|^N$.
  * Bước khởi tạo ($i=1$): $v_1(t) = P(t \mid \text{<s>}) \cdot P(w_1 \mid t)$.
  * Bước truy hồi ($i = 2 \dots n$):
    $$v_i(t) = \max_{t' \in T} \Big[ v_{i-1}(t') \cdot P(t \mid t') \Big] \cdot P(w_i \mid t)$$
    Lưu `backpointer[i][t]` là nhãn $t'$ đạt cực đại để truy vết ngược từ cuối câu về đầu câu.

#### Ví dụ tính tay Thuật toán Viterbi
Cho 2 nhãn `N` (Danh từ), `V` (Động từ) và câu 2 từ: `"bé hát"`.
* Xác suất chuyển (Transition):
  * $P(N \mid \text{<s>}) = 0.8,\; P(V \mid \text{<s>}) = 0.2$
  * $P(N \mid N) = 0.2,\; P(V \mid N) = 0.8,\; P(N \mid V) = 0.6,\; P(V \mid V) = 0.4$
* Xác suất phát xạ (Emission):
  * $P(\text{"bé"} \mid N) = 0.5,\; P(\text{"bé"} \mid V) = 0.05$
  * $P(\text{"hát"} \mid N) = 0.1,\; P(\text{"hát"} \mid V) = 0.6$
* **Bước 1 (`w_1 = "bé"`):**
  * $v_1(N) = P(N \mid \text{<s>}) \cdot P(\text{"bé"} \mid N) = 0.8 \times 0.5 = \mathbf{0.40}$
  * $v_1(V) = P(V \mid \text{<s>}) \cdot P(\text{"bé"} \mid V) = 0.2 \times 0.05 = \mathbf{0.01}$
* **Bước 2 (`w_2 = "hát"`):**
  * Tính $v_2(N)$:
    * Từ $N$: $0.40 \times P(N \mid N) = 0.40 \times 0.2 = 0.08$ *(Max)*
    * Từ $V$: $0.01 \times P(N \mid V) = 0.01 \times 0.6 = 0.006$
    * $\Rightarrow v_2(N) = 0.08 \times P(\text{"hát"} \mid N) = 0.08 \times 0.1 = \mathbf{0.008}$ (`bp = N`)
  * Tính $v_2(V)$:
    * Từ $N$: $0.40 \times P(V \mid N) = 0.40 \times 0.8 = 0.32$ *(Max)*
    * Từ $V$: $0.01 \times P(V \mid V) = 0.01 \times 0.4 = 0.004$
    * $\Rightarrow v_2(V) = 0.32 \times P(\text{"hát"} \mid V) = 0.32 \times 0.6 = \mathbf{0.192}$ (`bp = N`)
* **Truy vết ngược:** $\max(v_2) = v_2(V) = 0.192 \rightarrow \text{bp}(2, V) = N \Rightarrow$ Chuỗi nhãn tối ưu là **`bé/N hát/V`**.

### 6.2. Phân tích cú pháp (Parsing)
* **Constituency Parsing (CFG / PCFG):** Biểu diễn câu thành cây cụm từ (`S → NP VP`, `NP → Det N`). PCFG gán xác suất cho mỗi luật sinh; dùng thuật toán **CKY** (dạng chuẩn Chomsky CNF) để tìm cây có xác suất lớn nhất.
* **Dependency Parsing (Phân tích phụ thuộc):** Biểu diễn quan hệ nhị phân có hướng `head → dependent` (VD: `nsubj`, `dobj`, `amod`). Hiệu quả cao cho ngôn ngữ trật tự từ linh hoạt và hỗ trợ trích xuất quan hệ.

---

## 7. Buổi 7: Ngữ nghĩa học, BoW, TF-IDF, LSA, LDA & Phân cụm

### 7.1. Bag-of-Words (BoW) và TF-IDF
* **BoW (`CountVectorizer`):** Mỗi văn bản là vector đếm số lần xuất hiện của từng từ trong từ điển. Nhược điểm: từ xuất hiện phổ biến ở mọi văn bản (nhưng ít mang nghĩa phân biệt) lại có giá trị lớn.
* **TF-IDF (`TfidfVectorizer`):** Cân bằng giữa độ phổ biến trong 1 văn bản (**TF**) và độ hiếm trong toàn bộ tập văn bản (**IDF**):
  $$\text{TF}(t, d) = \text{count}(t, d) \quad \text{(hoặc } \frac{\text{count}(t,d)}{\text{tổng số từ trong } d}\text{)}$$
  $$\text{IDF}(t) = \log \left(\frac{N}{df_t}\right) \quad \text{hoặc chuẩn scikit-learn: } \text{IDF}(t) = \ln\left(\frac{1 + N}{1 + df_t}\right) + 1$$
  $$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$
  *(Mặc định `TfidfVectorizer` trong scikit-learn còn chuẩn hóa L2 cho từng vector hàng để độ dài bằng 1).*

#### Ví dụ tính tay TF-IDF (công thức chuẩn $\log_{10}$)
Tập $N = 3$ văn bản:
* $d_1$: `"AI thay đổi thế giới"`
* $d_2$: `"AI giúp học tập"`
* $d_3$: `"bóng đá thế giới"`

Tính TF-IDF (dùng TF thô = số lần xuất hiện) cho từ `"AI"` và `"bóng"` trong $d_1, d_3$:
* Từ `"AI"`: xuất hiện ở 2 văn bản ($df = 2$) $\Rightarrow \text{IDF}(\text{"AI"}) = \log_{10}(3/2) \approx 0.176$. Trong $d_1$: $\text{TF-IDF} = 1 \times 0.176 = 0.176$.
* Từ `"bóng"`: chỉ xuất hiện ở 1 văn bản ($df = 1$) $\Rightarrow \text{IDF}(\text{"bóng"}) = \log_{10}(3/1) \approx 0.477$. Trong $d_3$: $\text{TF-IDF} = 1 \times 0.477 = 0.477$ *(trọng số cao hơn vì đặc trưng riêng cho $d_3$)*.

### 7.2. Topic Modeling & Giảm chiều: LSA vs LDA
| Tiêu chí | LSA (Latent Semantic Analysis) | LDA (Latent Dirichlet Allocation) |
| :--- | :--- | :--- |
| **Bản chất toán học** | Phân rã giá trị suy biến **SVD** trên ma trận TF-IDF: $X \approx U_k \Sigma_k V_k^T$ | Mô hình sinh xác suất Bayes (phân phối Dirichlet) |
| **Đầu vào chuẩn** | Ma trận **TF-IDF** | Ma trận **BoW (CountVectorizer)** *(số nguyên không âm)* |
| **Thư viện sklearn** | `TruncatedSVD(n_components=k)` | `LatentDirichletAllocation(n_components=k)` |
| **Diễn giải kết quả** | Thành phần có thể âm/dương; giảm chiều cực nhanh trước khi phân cụm | Mỗi văn bản là phân phối xác suất trên các chủ đề; mỗi chủ đề là phân phối xác suất trên từ vựng (dễ đọc từ khóa nhất) |

### 7.3. Phân cụm văn bản: K-Means vs K-Medoids
* **K-Means:** Tâm cụm (**centroid**) là **vector trung bình** của các điểm trong cụm. Nhanh, nhưng nhạy cảm với nhiễu/outlier và tâm cụm không phải là một văn bản thật.
* **K-Medoids (PAM):** Tâm cụm (**medoid**) là **một văn bản thật nằm trong tập dữ liệu** sao cho tổng khoảng cách (thường dùng **Cosine Distance**) từ các điểm trong cụm đến nó là nhỏ nhất. Bền vững hơn trước outlier và dễ lấy bài viết đại diện cho từng cụm.

---

## 8. Bảng tổng hợp Độ đo đánh giá & Chiến lược chọn thuật toán

### 8.1. Các độ đo đánh giá phân lớp (Classification Metrics)
Giả sử có ma trận nhầm lẫn ($TP, FP, FN, TN$):
* $\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$
* $\text{Precision} = \frac{TP}{TP + FP}$ *(trong số các mẫu dự đoán Dương, bao nhiêu % đúng)*
* $\text{Recall} = \frac{TP}{TP + FN}$ *(trong số các mẫu thực sự Dương, tìm ra được bao nhiêu %)*
* $\text{F1-score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$

**Phân biệt `Micro` vs `Macro` average (rất hay hỏi trong đề thầy Thành):**
* **`macro-average`:** Tính F1 riêng cho từng lớp rồi lấy **trung bình cộng đều** $\frac{1}{|C|}\sum_c F1_c$. Đánh giá công bằng cả lớp thiểu số (quan trọng khi dữ liệu mất cân bằng).
* **`micro-average`:** Cộng gộp toàn bộ $TP, FP, FN$ của mọi lớp rồi mới tính F1. Trong bài toán phân lớp đơn nhãn (multi-class), `F1-micro = Accuracy`.

### 8.2. Độ đo đánh giá phân cụm (Clustering Metrics)
* **Silhouette Score** $\in [-1, 1]$: Càng gần $+1$ cụm càng tách biệt rõ ràng; gần $0$ là chồng lấn; âm là gán sai cụm.

### 8.3. Checklist nhanh khi đọc đề thi trên máy
1. **Đề cho đoạn văn + yêu cầu đếm/tìm câu/vẽ WordCloud:** `pyvi.ViTokenizer.tokenize` → `re.search(..., re.I)` → `Counter` → `WordCloud.generate_from_frequencies`.
2. **Đề cho Excel nhiều sheet (tên sheet = nhãn) + sheet `Test`:** Đọc `pd.read_excel(path, sheet_name=None)` → gộp các sheet train kèm cột `label` → `Pipeline([Vectorizer, Model])` → `StratifiedKFold(n_splits=5)` → `cross_validate` lấy `accuracy`, `f1_macro`, `f1_micro` → `fit` toàn bộ tập train và `predict` sheet `Test`.
3. **Đề cho dữ liệu ít nhãn + nhiều dòng chưa nhãn:** `TfidfVectorizer` + `SelfTrainingClassifier` hoặc `Turney SO-PMI`.
4. **Đề cho 50–100 bài báo không nhãn:** `TfidfVectorizer` + `TruncatedSVD` (LSA) hoặc `CountVectorizer` + `LatentDirichletAllocation` (LDA) → `KMeans` & `K-Medoids` (cosine) → in Top 10 từ khóa mỗi cụm.
5. **Đề cho `annotation.json` Label Studio:** Parse `annotations[0]['result']` → lọc bỏ nhãn `'O'` → train `spacy.blank('vi')` với pipe `'ner'`.
