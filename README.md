# Credit Risk Prediction — ID/X Partners (Project-Based Internship)

> Model *machine learning* untuk memprediksi **risiko kredit** pada perusahaan *multifinance*, menggunakan **LendingClub Loan Dataset (2007–2014)**. Pelabelan mengikuti **standar Kolektibilitas / SLIK OJK**, dan model dibangun **bebas *data leakage*** agar hasilnya dapat dipertanggungjawabkan.

**Project-Based Internship · Data Scientist · ID/X Partners × Rakamin Academy**

---

## 📌 Latar Belakang & Tujuan Bisnis

Klien (perusahaan *multifinance*) menghadapi **default rate ±11,9%**, setara potensi kerugian yang besar dari pokok pinjaman gagal tertagih. Tujuan proyek: membangun model yang **menilai risiko kredit calon peminjam pada saat pengajuan**, sehingga perusahaan dapat menolak/menyaring aplikasi berisiko tinggi lebih dini, memantau peminjam berisiko sedang, dan mempercepat persetujuan peminjam sehat — guna **mengurangi kerugian** dan **mengoptimalkan keputusan bisnis**.

## 📊 Dataset

- **Sumber:** LendingClub Loan Dataset 2007–2014 (disediakan ID/X Partners × Rakamin).
- **Ukuran:** 466.285 baris × 75 kolom (data pinjaman yang **disetujui**).
- **Panduan kolom:** `LCDataDictionary.xlsx`.

> ⚠️ File CSV (~240 MB) **tidak disertakan** dalam repo ini karena melebihi batas GitHub. Lihat bagian [Cara Menjalankan](#️-cara-menjalankan).

## 🎯 Definisi Target — 3 Kelas (Standar OJK)

Dataset tidak memiliki label *good/bad* eksplisit, sehingga target dibuat dari kolom `loan_status` mengikuti **Kolektibilitas OJK**, lalu dikelompokkan ke **3 kelas** sesuai definisi NPL perbankan (NPL = menunggak 90+ hari = Kol-3/4/5):

| `loan_status` (LendingClub) | Kolektibilitas | Kelas |
|---|---|---|
| Fully Paid · Current · Does not meet policy: Fully Paid | Kol-1 | **Lancar** (*Performing*) |
| In Grace Period · Late (16–30 days) | Kol-2 | **DPK** (dipantau) |
| Late (31–120 days) · Default · Charged Off · Does not meet policy: Charged Off | Kol-3/4/5 | **NPL** (*Non-Performing*) |

**Distribusi (imbalanced):** Lancar 88,13% · DPK 0,94% · NPL 10,93%.

*Catatan jujur: `Late (31–120 days)` dimasukkan ke NPL (mengikuti batas 90+ hari & kebijakan charge-off LendingClub) — sebuah aproksimasi karena bucket LendingClub memotong batas Kol-2/Kol-3. Kelas DPK sangat kecil (<1%) sehingga sulit diprediksi.*

## 🔬 Metodologi (CRISP-DM)

1. **Business Understanding** — merumuskan masalah & tujuan klien.
2. **Data Understanding** — struktur data, statistik deskriptif, kualitas data (missing/duplikat).
3. **EDA** — analisis univariat & bivariat (risiko per grade, suku bunga, DTI, korelasi).
4. **Data Preparation** — *feature engineering*, penanganan *missing value*, encoding, scaling, split train/test (stratified) — seluruhnya dalam `Pipeline` agar bebas kebocoran.
5. **Modelling** — Logistic Regression, Random Forest, XGBoost (dengan pembobotan kelas).
6. **Evaluation** — metrik multikelas yang sesuai untuk data *imbalanced*.

## 🚫 Catatan Anti-*Data Leakage* (pembeda utama)

Banyak solusi atas tugas ini melaporkan ROC-AUC ~0,98 — namun itu **semu** karena menahan kolom yang baru diketahui **setelah** pinjaman berjalan (mis. `last_pymnt_amnt`, `last_pymnt_d`, `recoveries`, `total_pymnt`, `out_prncp`). Karena keputusan kredit dibuat **saat pengajuan**, kolom-kolom tersebut **dibuang** di proyek ini. Hasilnya: ROC-AUC realistis ~0,66–0,68 — angka yang jujur dan dapat dipertanggungjawabkan ke regulator.

**Fitur tambahan yang sah:** flag riwayat tunggakan (`has_delinq`, `has_record`, `has_major_derog`), `sub_grade` (35 tingkat), dan rasio beban (`loan_to_income`, `installment_to_income`).

## 🧪 Hasil & Evaluasi

Evaluasi pada *test set* (93.257 baris, stratified):

| Model | Accuracy | Balanced Acc | F1-macro | Recall-NPL | ROC-AUC (OvR) | Gap overfit (F1 train−test) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0,508 | 0,465 | 0,320 | 0,463 | 0,664 | 0,000 |
| Random Forest | 0,668 | 0,426 | **0,359** | **0,588** | **0,679** | 0,317 |
| XGBoost | 0,539 | 0,465 | 0,332 | 0,556 | 0,676 | 0,032 |

**Temuan utama**
- Kelas **Lancar** & **NPL** dapat dibedakan dengan layak; **DPK** nyaris tak terprediksi (F1 ≈ 0,006) karena sampelnya <1% — keterbatasan data, bukan kesalahan model.
- **Random Forest** memberi F1-macro & Recall-NPL tertinggi, **tetapi overfitting** (selisih train–test 0,32).
- **XGBoost** menjadi **keseimbangan terbaik**: stabil (selisih 0,03) dengan Recall-NPL 0,556 dan ROC-AUC 0,676 → kandidat model produksi.
- **Logistic Regression** paling stabil & interpretable, cocok sebagai *baseline* yang dapat dijelaskan ke *stakeholder*.
- Faktor risiko dominan: **sub_grade, suku bunga, DTI, term, rasio beban, flag tunggakan**.

**Dampak bisnis (estimasi proxy pada test set):** model menandai **58,7% NPL** (5.988 dari 10.193), setara **~$87 juta** eksposur pokok yang berpotensi dicegah.

## 💡 Rekomendasi Bisnis

1. **Lancar** → jalur persetujuan cepat.
2. **DPK** → tetap disetujui dengan **pemantauan ketat / limit & bunga disesuaikan**.
3. **NPL (prediksi)** → **tolak atau tinjau manual** — segmen penekan kerugian.
4. **Atur ambang probabilitas** sesuai selera risiko (naikkan sensitivitas terhadap NPL bila prioritasnya menekan kerugian).
5. **Latih ulang berkala** mengikuti perubahan perilaku pembayaran.

## 📁 Struktur Repository

```
credit-risk-prediction-idx-partners/
├── README.md
├── .gitignore
├── notebook/
│   └── credit_risk_idx_partners_v2.ipynb   # notebook utama (Tahap 1–7)
└── script/
    └── credit_risk_idx_partners_v2.py      # versi skrip .py
```

## ⚙️ Cara Menjalankan

**Via Kaggle (disarankan):**
1. Buat notebook baru → **+ Add Input** → unggah/pilih dataset `loan_data_2007_2014.csv`.
2. Buka `notebook/credit_risk_idx_partners_v2.ipynb`, lalu **Run All**. Path dataset terdeteksi otomatis.

**Via lokal:**
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
# letakkan loan_data_2007_2014.csv di folder kerja, lalu:
python script/credit_risk_idx_partners_v2.py
```

> Untuk iterasi cepat, ubah `SAMPLE_SIZE = None` menjadi mis. `120_000` pada sel konfigurasi.

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `matplotlib` · `seaborn`

## 👤 Author

**Ibrahim Irfanul Haq** — Data Scientist Virtual Internship, ID/X Partners × Rakamin Academy.

- LinkedIn: https://www.linkedin.com/in/ibrahimirfanulhaq/
- Notebook (Kaggle): https://www.kaggle.com/ibrahimirfanulhaq

---
*Dataset & studi kasus merupakan bagian dari Project-Based Internship Rakamin Academy × ID/X Partners.*
