# Task2_AI_13524086

Task #2 Seleksi Laboratorium Inteligensi Buatan, Al Farabi (13524086).

Repositori ini berisi dua bagian.

1. **Local Search**, berupa dokumen spesifikasi Tugas Besar dengan studi kasus
   Penjadwalan Ujian Akhir Semester, beserta proof of concept Python yang
   mengimplementasikan Hill-Climbing (4 varian), Simulated Annealing, dan Genetic
   Algorithm.
2. **DTL, LR, dan SVM**, berupa implementasi Decision Tree Learning (CART),
   Logistic Regression, dan Support Vector Machine secara from scratch dengan
   NumPy untuk Kaggle Competition `ai-lab-recruitment-task-2`. Termasuk
   stratified k-fold, macro F1, dan pencarian threshold, semuanya ditulis
   sendiri. scikit-learn hanya dipakai sebagai pembanding di satu bagian
   notebook dan tidak menyentuh jalur mana pun yang menuju `submission.csv`.

## Struktur

```
src/local_search/     PoC Local Search
src/dtl_lr_svm/       implementasi DTL, LR, SVM
notebooks/            notebook eksperimen
instances/            instance persoalan Local Search (JSON)
results/              keluaran eksperimen (csv, png)
docs/                 dokumen spesifikasi dan write-up (PDF)
```

Dokumen di `docs/`.

| Berkas | Isi |
|---|---|
| `spec-local-search.pdf` | dokumen spesifikasi Tugas Besar Local Search, 15 halaman |
| `writeup-ml.pdf` | write-up DTL, LR, dan SVM, tepat 5 halaman |
| `Task2_AI_13524086.pdf` | PDF gabungan untuk pengumpulan, 20 halaman |

Seluruh istilah pada dokumen tersebut diverifikasi terhadap transkrip video kuliah
Beyond Classical Search. Konvensi terpentingnya, algoritma **memaksimalkan** state
value `h(x) <= 0` dengan `h = 0` sebagai global maximum.

## Setup

Butuh Python 3.11. Versi 3.14 belum didukung sebagian paket sains yang dipakai.

```bash
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

`requirements.txt` sengaja hasil `pip freeze`, bukan daftar dependensi langsung,
supaya lingkungannya bisa dibangun ulang persis. Dependensi yang benar-benar
dipakai cuma numpy, pandas, scikit-learn sebagai pembanding, matplotlib, dan
jupytext.

## Cara Run

### Bangkitkan instance

```bash
.venv/Scripts/python.exe -m src.local_search.make_instances
```

Menghasilkan `instances/small.json`, `medium.json`, dan `large.json`. Setiap
instance dikonstruksi dari solusi rujukan yang dijamin feasible, jadi persoalannya
dijamin punya solusi dan nilai `h*` rujukan bisa dipakai sebagai pembanding.

### Jalankan pencarian

```bash
.venv/Scripts/python.exe -m src.local_search.main --algo sa --instance instances/medium.json --seed 42 --plot
```

| Flag | Arti |
|---|---|
| `--algo` | `steepest`, `sideways`, `stochastic`, `restart`, `sa`, atau `ga` |
| `--instance` | berkas instance JSON |
| `--seed` | seed RNG, default 42, seluruh eksperimen reproducible |
| `--plot` | simpan grafik dan CSV history ke `results/` |
| `--quiet` | hanya cetak ringkasan satu baris |

Keluarannya memuat state awal, progres nilai objective function selama pencarian,
state akhir, rincian penalti per constraint, dan metrik khas tiap algoritma.
Jalankan dengan `--help` untuk parameter per algoritma.

Instance `large` butuh pendinginan lebih lambat daripada default, gunakan
`--alpha 0.99995 --max-iter 500000`.

### Jalankan eksperimen lengkap

```bash
.venv/Scripts/python.exe -m src.local_search.experiments
```

Sekitar 8 menit. Hasilnya disimpan sebagai CSV di `results/`, lalu dibaca oleh
notebook `notebooks/local_search/eksperimen.ipynb`.

### Jalankan self-check

Setiap modul memuat pemeriksaan yang bisa dijalankan langsung.

```bash
.venv/Scripts/python.exe -m src.local_search.problem
```

Ganti `problem` dengan `hill_climbing`, `simulated_annealing`, atau `genetic`.
Pemeriksaan di `problem` antara lain memastikan perhitungan selisih `h` yang cepat
menghasilkan nilai yang persis sama dengan menghitung ulang dari nol. Tanpa
pemeriksaan itu seluruh hasil eksperimen tidak bisa dipercaya, karena kesalahan
pada perhitungan selisih tidak memunculkan error dan hanya membuat angkanya salah
diam-diam.

## Cara Run, bagian DTL, LR, dan SVM

Berkas `data/train.csv`, `data/test.csv`, dan `data/sample_submission.csv` diunduh
dari halaman kompetisi dan tidak ikut di-commit.

### Jalankan self-check

Sama seperti bagian Local Search, setiap modul bisa dijalankan langsung.

```bash
.venv/Scripts/python.exe -m src.dtl_lr_svm.preprocessing
```

Ganti `preprocessing` dengan `validation`, `tree`, `logreg`, atau `svm`.

| Modul | Yang diperiksa |
|---|---|
| `preprocessing` | kolom train dan test sejajar, one-hot eksklusif, aturan gagal bayar masih deterministik, standardisasi tidak bocor dari fold validasi |
| `validation` | macro F1 terhadap kasus yang jawabannya dihitung tangan, fold disjoint dan proporsional, threshold tuning tidak memperburuk |
| `tree` | pencarian split tervektorisasi identik dengan enumerasi Gini naif, threshold nilai asli setara dengan kode bin, `max_depth` dan `min_samples_leaf` dipatuhi |
| `logreg` | gradient check numerik untuk `w` dan `b`, loss tetap berhingga pada `\|z\| = 800`, loss turun monoton |
| `svm` | label benar-benar diubah ke -1 dan +1, `\|\|w\|\|` di dalam bola proyeksi, Platt scaling monoton |

Dua pemeriksaan yang paling menyelamatkan waktu adalah gradient check di `logreg`
dan pemeriksaan label di `svm`. Keduanya menangkap kesalahan yang tidak
memunculkan error apa pun dan hanya membuat modelnya diam-diam salah.

### Jalankan notebook

```bash
.venv/Scripts/jupytext.exe --to notebook --execute notebooks/dtl_lr_svm/01-eda.py
.venv/Scripts/jupytext.exe --to notebook --execute notebooks/dtl_lr_svm/02-model.py
```

Notebook pertama berisi EDA, notebook kedua menjalankan sweep hyperparameter
ketiga model dan membandingkannya dengan scikit-learn pada indeks fold yang persis
sama. Sekitar 4 menit. Setiap konfigurasi dicatat ke `results/ml_experiments.csv`
beserta waktunya, supaya bisa disandingkan dengan skor leaderboard nanti.

### Tuning model final dan submission

Pemilihan final mengulang 5-fold CV pada lima seed untuk setiap kandidat teratas.
Hasil lengkap ditulis ke `results/ml_tuning.csv`, sedangkan parameter dan
threshold pemenang ditulis ke `results/ml_final.json`.

```bash
.venv/Scripts/python.exe -m src.dtl_lr_svm.tuning
.venv/Scripts/python.exe -m src.dtl_lr_svm.submit --model tree
```

Perintah kedua melatih ulang satu CART buatan sendiri pada seluruh 28.800 baris
train, lalu menulis `submission.csv`. Sebelum selesai, modul membaca ulang CSV
dan memastikan kolom, jumlah baris, urutan `person_id`, serta label 0 dan 1
persis mengikuti `data/sample_submission.csv`.

CSV dapat diunggah melalui halaman kompetisi atau Kaggle CLI.

```bash
.venv/Scripts/kaggle.exe competitions submit -c ai-lab-recruitment-task-2 -f submission.csv -m "CART scratch, repeated 5x5 CV"
```

Kedua model linear juga bisa dihasilkan. Keduanya tidak akan mengalahkan pohon,
dan memang bukan untuk itu. Gunanya mengisi tabel CV lawan leaderboard untuk
ketiga algoritma di write-up, karena satu pasang angka saja tidak cukup untuk
menyimpulkan hubungan antara skor lokal dan skor publik.

```bash
.venv/Scripts/python.exe -m src.dtl_lr_svm.submit --model logreg
```

```bash
.venv/Scripts/python.exe -m src.dtl_lr_svm.submit --model svm
```

Threshold keduanya dicari lebih dulu lewat cross validation, bukan dari prediksi
model terhadap data yang sudah dilihatnya, lalu modelnya dilatih ulang pada
seluruh train. Setiap CSV selalu berasal dari satu model tunggal, tidak pernah
gabungan.

Gambar pohonnya juga dibangkitkan dari spesifikasi yang sama, bukan dari sweep di
notebook, supaya berkas dot dan `submission.csv` tidak pernah berasal dari pohon
yang berbeda.

```bash
.venv/Scripts/python.exe -m src.dtl_lr_svm.submit --export-dot
```

### Hasil validasi

5-fold stratified CV, seed 42, di seluruh 28.800 baris train, threshold
dioptimalkan pada prediksi out-of-fold.

| Model | implementasi sendiri | scikit-learn | selisih |
|---|---:|---:|---:|
| Decision Tree CART | **0,87288** | 0,87385 | -0,00097 |
| Logistic Regression | 0,84344 | 0,84363 | -0,00019 |
| SVM linear | 0,84261 | 0,84373 | -0,00112 |

Setelah kandidat CART teratas diulang pada lima pembagian fold, model final
adalah `max_depth=None`, `min_samples_leaf=50`, dan `max_bins=128`. Rata-rata
macro F1-nya **0,87073** dengan simpangan baku 0,00175 antar seed. Threshold
finalnya 0,473315, yaitu median threshold optimal kelima prediksi out-of-fold.
Model yang dilatih pada seluruh train menghasilkan 1.434 prediksi kelas 1 dari
7.200 baris test.

Pohon mengungguli kedua model linear sekitar 0,03, dan selisih itu jauh lebih
besar daripada `cv_std` mana pun yang berkisar 0,002 sampai 0,005. Penyebabnya
batas keputusan pada `loan_percent_income` dan `loan_int_rate` bukan hyperplane.
Kedua model linear sendiri berimpit, karena keduanya classifier linear pada fitur
yang sama dan hanya berbeda fungsi loss.

### Skor validasi lokal lawan skor leaderboard

Ketiga algoritma disubmit satu kali masing-masing memakai konfigurasi terbaiknya
sendiri. Tujuannya bukan mencari skor tertinggi, melainkan menguji apakah skor CV
bisa dipercaya sebagai penduga skor publik. Skor CV CART dihitung pada threshold
0,4733 yang benar-benar dipakai `submission.csv`, bukan pada threshold optimal
seed 42 sendiri, supaya kedua sisinya memakai ambang yang sama.

| Model yang disubmit | CV 5-fold, seed 42 | Public leaderboard | selisih |
|---|---:|---:|---:|
| CART, `leaf=50, bins=128` | 0,86917 | **0,86858** | -0,00059 |
| Logistic Regression, balanced | 0,84404 | 0,83859 | -0,00545 |
| SVM Pegasos, `lambda=1e-3` | 0,84261 | 0,83557 | -0,00704 |

Ketiganya di bawah skor CV, antara 0,0006 dan 0,0070. Besarnya tidak seragam, jadi
yang bisa diklaim cuma arahnya. Karena arah itu sama untuk tiga algoritma yang
sangat berbeda, ini pergeseran sistematis dari beda sampel dan dari threshold yang
disetel pada prediksi out-of-fold, bukan overfitting yang khas satu model. Selisih
terbesarnya masih di bawah simpangan baku bootstrap 0,0087 yang diukur sebelum
menyubmit apa pun. Yang terpenting, **urutan ketiganya di leaderboard sama persis
dengan urutannya di CV**, dan itulah yang sebenarnya dibutuhkan untuk memilih
model.

Posisi pada papan publik sengaja tidak dibahas. Papan itu dihitung dari 30% data
test sedangkan peringkat final dari 70% sisanya, dan derau 0,0087 di atas cukup
besar untuk menggeser posisi tanpa modelnya berubah sedikit pun. Itu pula alasan
sisa jatah submission sengaja tidak dipakai untuk probing.

Temuan yang paling menentukan datang dari EDA. Nilai
`previous_loan_defaults_on_file = Yes` berarti pinjaman selalu ditolak, di seluruh
14.629 baris tanpa kecuali, jadi separuh dataset bisa diputuskan tanpa model.
Persoalan sebenarnya cuma ada di subset `No`, dan subset itu justru hampir
seimbang dengan 45,2% disetujui. Ketidakseimbangan 3,5 banding 1 yang terlihat di
permukaan sebagian besar semu. Pohon menemukan aturan ini sendiri sebagai split
pertama.

## Hasil Eksperimen

Instance `medium` dengan N=40 dan ruang pencarian sekitar `1,48 x 10^78`, 10 seed,
parameter default, solusi rujukan `h* = -1420,20`.

Rata-rata bukan ukuran yang tepat di sini. Run yang gagal bernilai sekitar
-100.000 sementara run yang berhasil bernilai sekitar -1.300, jadi satu kegagalan
saja sudah menarik rata-rata jauh ke bawah. Tabel ini memakai median dan banyaknya
run yang feasible.

| Algoritma | median `h` | `h` terbaik | feasible | mean iterasi | mean detik |
|---|---:|---:|:---:|---:|---:|
| Steepest-Ascent HC | -156.706 | -1.400,75 | 1/10 | 46 | 0,06 |
| Sideways Move HC | -156.706 | -1.400,75 | 1/10 | 56 | 0,07 |
| Stochastic HC | -150.455 | -1.302,75 | 2/10 | 20.000 | 1,29 |
| Random Restart HC | -1.380,25 | -1.308,75 | 7/10 | 290 | 0,54 |
| **Simulated Annealing** | **-1.356,25** | **-1.280,20** | **8/10** | 44.401 | 2,96 |
| Genetic Algorithm | -94.572 | -1.291,15 | 4/10 | 2.000 | 8,05 |

Empat hal yang menonjol.

**Yang membedakan algoritma di sini bukan kualitas solusinya, tapi seberapa sering
solusinya ketemu.** Di antara run yang berhasil, keenam algoritma menghasilkan
jadwal yang mutunya mirip, semuanya di kisaran -1.280 sampai -1.400 dan semuanya
mengungguli solusi rujukan. Bedanya ada di angka feasible, dari 1/10 sampai 8/10.

**Hill-Climbing dasar hampir selalu gagal.** Berhenti di local maximum pertama
yang ditemuinya, dan pada instance ini local maximum pertama masih jauh dari
wilayah feasible. Kemampuan keluar dari local maximum jauh lebih menentukan
daripada kualitas pendakiannya, yang terlihat dari Random Restart dan Simulated
Annealing yang sama-sama unggul walaupun caranya berbeda.

**Sideways Move hampir tidak terpakai.** Dari 10 seed, hanya 1 yang menemui
wilayah datar. Pada seed itu sideways terpakai sampai batas 100 dan memang
memperbaiki hasil, tetapi pada 9 seed lainnya hasilnya identik dengan
Steepest-Ascent. Penyebabnya objective function di sini dibobot dengan banyaknya
mahasiswa terdampak, sehingga nilai `h` yang kembar persis nyaris tidak muncul.
Ini kebalikan dari n-queens, di mana `h` hanya cacah bilangan bulat kecil sehingga
nilai kembar melimpah dan sideways move sangat membantu.

**Genetic Algorithm paling tidak stabil, dan penyebabnya terukur.** Pada populasi
awal, individu terbaik hanya sekitar 1,6 kali lebih mungkin terpilih dibanding
individu sembarang. Beda satu pelanggaran hard constraint, yang justru menentukan
feasible atau tidak, cuma sekitar 0,5% dari rentang fitness sehingga tenggelam.
Ini kelemahan klasik fitness proportionate selection. Prediksinya, menaikkan
mutasi akan memperburuk roulette tapi memperbaiki tournament, dan itu terbukti,
roulette turun dari 3/5 ke 0/5 sedangkan tournament naik dari 2/5 ke 3/5.

Rincian dan angka pendukungnya ada di `notebooks/local_search/eksperimen.ipynb`.

## Author

Al Farabi, 13524086
