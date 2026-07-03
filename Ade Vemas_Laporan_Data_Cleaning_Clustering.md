# Laporan Tugas: Data Cleaning & Unsupervised Learning (Clustering)
## Segmentasi Pelanggan — Customer Personality Analysis

---

## 1. Deskripsi Dataset

| Item | Keterangan |
|---|---|
| Nama Dataset | Customer Personality Analysis (Marketing Campaign Dataset) |
| Sumber | Kaggle — [imakash3011/customer-personality-analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) (disediakan oleh Dr. Omar Romero-Hernandez) |
| Jumlah baris (mentah) | 2.240 baris |
| Jumlah kolom (mentah) | 29 kolom |
| Domain | Perilaku pelanggan & respons kampanye pemasaran suatu perusahaan retail |
| Relevansi untuk clustering | Berisi data demografi (usia, pendidikan, status pernikahan, pendapatan, jumlah anak) dan data perilaku belanja (nilai belanja per kategori produk, jumlah transaksi per kanal) yang sangat sesuai untuk segmentasi pelanggan (customer segmentation) |

File dataset mentah asli (`marketing_campaign.csv`) dilampirkan bersama laporan ini.

---

## 2. Kecacatan Data yang Ditemukan pada Data Mentah

Sebelum proses cleaning, dilakukan pemeriksaan awal (data understanding) dan ditemukan beberapa kecacatan berikut:

| No | Jenis Kecacatan | Detail Temuan |
|---|---|---|
| 1 | **Missing Values** | Kolom `Income` memiliki **24 nilai kosong (NaN)** dari 2.240 baris |
| 2 | **Data Duplikat** | Tidak ditemukan baris atau `ID` pelanggan yang duplikat persis, namun proses pengecekan & penghapusan duplikat tetap dilakukan sebagai bagian standar pipeline cleaning |
| 3 | **Format/Kategori Tidak Konsisten** | Kolom `Marital_Status` memiliki kategori yang tidak valid sebagai status pernikahan, yaitu `Alone` (3 baris), `Absurd` (2 baris), dan `YOLO` (2 baris) — kemungkinan besar input error/typo |
| 4 | **Outlier Ekstrem** | `Year_Birth` memiliki nilai **1893, 1899, 1900** (usia tidak wajar >100 tahun); `Income` memiliki nilai ekstrem **666.666** (jauh di luar rentang wajar pelanggan lain) |
| 5 | **Kolom Tidak Informatif** | `Z_CostContact` dan `Z_Revenue` bernilai konstan di seluruh baris (variansi = 0), sehingga tidak berkontribusi pada analisis |

---

## 3. Tahapan Data Cleaning

1. **Penanganan Missing Values**
   Nilai kosong pada `Income` diimputasi menggunakan **median per kelompok `Education`** (bukan median global), karena tingkat pendidikan berkorelasi dengan besaran pendapatan, dan median lebih tahan terhadap outlier dibandingkan rata-rata.

2. **Penanganan Data Duplikat**
   Dilakukan `drop_duplicates()` terhadap seluruh baris dan terhadap kolom `ID` secara khusus untuk memastikan setiap pelanggan hanya terhitung satu kali. Hasil: tidak ada baris yang terhapus (dataset memang tidak memiliki duplikat persis), namun langkah ini tetap dijalankan sebagai bagian dari standar proses.

3. **Standardisasi Kategori Tidak Konsisten**
   Kategori `Alone`, `Absurd`, dan `YOLO` pada `Marital_Status` digabungkan ke kategori `Single`, karena secara jumlah sangat sedikit dan diasumsikan sebagai input yang tidak valid.

4. **Penanganan Outlier**
   Baris dengan `Year_Birth < 1940` dan `Income > 200.000` dihapus dari dataset karena dianggap sebagai anomali data entry yang dapat mendistorsi hasil clustering (algoritma K-Means sangat sensitif terhadap outlier).

5. **Feature Engineering**
   Dibuat fitur turunan yang lebih bermakna untuk analisis segmentasi:
   - `Age` = 2015 − `Year_Birth`
   - `Total_Spending` = jumlah seluruh kolom `Mnt*` (belanja per kategori produk)
   - `Total_Purchases` = jumlah seluruh kolom `Num*Purchases` (transaksi dari semua kanal)
   - `Customer_Tenure_Days` = lama pelanggan terdaftar, dihitung dari `Dt_Customer`
   - `Total_Children` = `Kidhome` + `Teenhome`

   Kolom `ID`, `Z_CostContact`, `Z_Revenue`, dan `Dt_Customer` dibuang karena tidak lagi diperlukan.

6. **Encoding Data Kategorikal**
   Kolom `Education` dan `Marital_Status` diubah menjadi variabel numerik menggunakan **One-Hot Encoding**, agar dapat diproses oleh algoritma clustering berbasis jarak.

7. **Scaling / Normalisasi**
   Seluruh fitur numerik distandarisasi menggunakan **StandardScaler** (mean = 0, std = 1), agar fitur dengan skala besar (misalnya `Income`) tidak mendominasi perhitungan jarak dibandingkan fitur dengan skala kecil (misalnya `Total_Children`).

Dataset hasil cleaning disimpan sebagai `marketing_campaign_cleaned.csv` (dilampirkan).

---

## 4. Implementasi Algoritma Clustering

Algoritma yang digunakan adalah **K-Means Clustering**.

### 4.1 Penentuan Jumlah Cluster Optimal

Digunakan dua metode evaluasi untuk menentukan jumlah cluster (k) terbaik: **Elbow Method** (inertia/WCSS) dan **Silhouette Score**, diuji untuk k = 2 hingga 10.

![Elbow Method dan Silhouette Score](elbow_silhouette.png)

| k | Inertia (WCSS) | Silhouette Score |
|---|---|---|
| 2 | 65.330,4 | **0,2010** (tertinggi) |
| 3 | 60.756,6 | 0,1379 |
| **4** | **58.175,3** | **0,1354** |
| 5 | 55.860,9 | 0,0841 |
| 6 | 53.672,9 | 0,0941 |
| 7 | 52.412,6 | 0,0963 |
| 8 | 51.416,9 | 0,0885 |
| 9 | 49.501,8 | 0,0832 |
| 10 | 48.549,5 | 0,0965 |

**Pemilihan k:** Silhouette Score tertinggi berada pada k=2, namun jumlah cluster tersebut dinilai terlalu general untuk kebutuhan segmentasi pemasaran yang actionable. Kurva Elbow mulai melandai ("siku") di sekitar **k=4**, dan nilai Silhouette Score pada k=4 (0,135) masih relatif kompetitif dibandingkan k=5–k=9. Oleh karena itu dipilih **k = 4** sebagai jumlah cluster akhir, sebagai titik keseimbangan antara kualitas pemisahan cluster dan kegunaan hasil segmentasi secara bisnis.

### 4.2 Hasil Akhir Clustering

Model final: **K-Means dengan k = 4**, `random_state = 42`, `n_init = 10`.
**Silhouette Score akhir: 0,1354**

---

## 5. Visualisasi Hasil Clustering

### 5.1 Visualisasi PCA 2D (seluruh fitur)

Dimensi data direduksi menjadi 2 komponen utama menggunakan PCA agar dapat divisualisasikan.

![Visualisasi Cluster PCA 2D](cluster_scatter_pca.png)

### 5.2 Visualisasi Income vs Total Spending

Visualisasi tambahan pada dua fitur bisnis yang mudah diinterpretasikan.

![Income vs Total Spending](cluster_scatter_income_spending.png)

### 5.3 Profil Rata-rata Tiap Cluster

![Perbandingan Income & Total Spending per Cluster](cluster_profile_bars.png)

| Cluster | Jumlah Pelanggan | Usia (rata²) | Income (rata²) | Total Spending (rata²) | Total Purchases (rata²) | Anak (rata²) | Tenure (hari) | Kunjungan Web/Bulan |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.026 | 43,1 | ~35.018 | ~96 | 7,8 | 1,2 | 319,3 | 6,4 |
| 1 | 602 | 51,1 | ~57.410 | ~715 | 20,9 | 1,2 | 406,8 | 5,8 |
| 2 | 437 | 46,7 | ~72.704 | ~1.258 | 20,8 | 0,2 | 359,6 | 2,9 |
| 3 | 171 | 45,0 | ~81.379 | ~1.619 | 20,8 | 0,2 | 358,8 | 3,1 |

---

## 6. Interpretasi Karakteristik Cluster

| Cluster | Nama Segmen | Karakteristik | Rekomendasi Strategi |
|---|---|---|---|
| **0** | Budget-Conscious | Income & belanja paling rendah, jumlah anak lebih banyak, paling sering mengunjungi website tetapi jarang bertransaksi | Berikan promo/diskon untuk mendorong konversi kunjungan menjadi transaksi |
| **1** | Mid-Value Loyal | Income & belanja menengah, masa keanggotaan (tenure) paling lama | Perkuat dengan program loyalitas untuk mempertahankan retensi |
| **2** | High-Value | Income & belanja tinggi, jarang mengunjungi web (kemungkinan lebih sering berbelanja langsung/katalog) | Fokuskan strategi cross-selling produk premium |
| **3** | Premium/VIP | Segmen terkecil, namun income & belanja tertinggi | Prioritaskan untuk program eksklusif/VIP dan penawaran produk high-end |

**Insight utama:** semakin tinggi income pelanggan, semakin tinggi pula total belanja dan semakin rendah jumlah anak serta frekuensi kunjungan web bulanan — mengindikasikan pelanggan dengan income lebih tinggi cenderung berbelanja lebih terarah/efisien.

---

## 7. Kesimpulan

Tugas ini telah menunjukkan alur lengkap pengolahan data mentah hingga menghasilkan insight bisnis, meliputi:

1. Pemilihan dataset publik (**Customer Personality Analysis**) yang memiliki kecacatan data nyata (missing values, kategori tidak konsisten, outlier).
2. Proses **Data Cleaning** yang mencakup penanganan missing values (imputasi median per grup), verifikasi duplikat, standardisasi kategori, penghapusan outlier, encoding data kategorikal, dan scaling/normalisasi.
3. Implementasi algoritma **Unsupervised Learning (K-Means Clustering)** dengan pemilihan jumlah cluster optimal berdasarkan **Elbow Method** dan **Silhouette Score**.
4. **Evaluasi dan visualisasi** hasil clustering melalui scatter plot PCA 2D, scatter plot fitur bisnis, serta profiling karakteristik tiap cluster.
5. Interpretasi bisnis dari 4 segmen pelanggan yang terbentuk, lengkap dengan rekomendasi strategi pemasaran untuk masing-masing segmen.

---

## Lampiran File

| File | Keterangan |
|---|---|
| `marketing_campaign.csv` | Dataset mentah (asli/raw) |
| `marketing_campaign_cleaned.csv` | Dataset hasil proses cleaning |
| `customer_segmentation_clustering.ipynb` | Source code lengkap (Jupyter Notebook) — dari data cleaning hingga clustering |
| `Laporan_Data_Cleaning_Clustering.md` (dokumen ini) | Laporan penjelasan tahapan pengerjaan |
