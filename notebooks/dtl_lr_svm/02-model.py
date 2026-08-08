"""Notebook pemodelan DTL, LR, dan SVM (format jupytext percent).

Dikonversi menjadi .ipynb dengan
    jupytext --to notebook --execute 02-model.py
"""
# %% [markdown]
# # DTL, Logistic Regression, dan SVM from scratch
#
# Al Farabi (13524086)
#
# Ketiga model di notebook ini ditulis sendiri dengan numpy saja, begitu pula
# stratified k-fold, macro F1, dan pencarian threshold-nya. scikit-learn hanya
# muncul di bagian 5 sebagai pembanding, dan tidak menyentuh jalur mana pun yang
# menuju `submission.csv`.
#
# Seluruh model dievaluasi pada **indeks fold yang persis sama**, 5-fold
# stratified dengan seed 42, sehingga selisih antar model tidak bisa berasal dari
# perbedaan pembagian data.

# %%
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
while not (ROOT / "data").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.dtl_lr_svm.logreg import LogisticRegressionScratch
from src.dtl_lr_svm.preprocessing import Standardizer, load_dataset
from src.dtl_lr_svm.svm import LinearSVMPegasos
from src.dtl_lr_svm.tree import DecisionTreeCART
from src.dtl_lr_svm.validation import (
    cross_validate,
    f1_macro,
    log_experiment,
    report,
    stratified_kfold,
)

plt.rcParams["figure.figsize"] = (7, 3.6)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

X, y, X_test, id_test, names, sample = load_dataset(ROOT / "data")
FOLDS = stratified_kfold(y, k=5, seed=42)

print(f"X {X.shape}, X_test {X_test.shape}, {len(names)} fitur")
print(f"fold: {[len(va) for _, va in FOLDS]}")
print(f"proporsi kelas 1 per fold: {[round(float(y[va].mean()), 4) for _, va in FOLDS]}")

hasil = []


def catat(nama, model, params, res, catatan=""):
    hasil.append({
        "model": nama, "implementasi": model, "params": params,
        "cv_mean": res["cv_mean"], "cv_std": res["cv_std"],
        "threshold": res["threshold"], "fit_s": res["fit_time"],
    })
    log_experiment(f"{model} {nama}", params, res, catatan=catatan)
    print(report(f"{nama} {params}", res))


# %% [markdown]
# ## 1. Decision Tree CART
#
# Varian yang dipilih adalah CART, bukan ID3 maupun C4.5. Delapan dari sebelas
# fitur di sini numerik kontinu, dan ID3 mengharuskan diskretisasi lebih dulu
# sehingga membuang informasi. Gain Ratio milik C4.5 tidak memberi keuntungan
# karena kardinalitas kategorikal di sini cuma 2, 4, dan 2, jadi bias yang mau
# dikoreksinya memang tidak ada. Kriteria splitnya Gini, yang lebih murah
# daripada entropy karena tidak memuat logaritma.
#
# Fitur numerik di-pre-bin ke paling banyak 64 quantile bin, dan Gini seluruh
# kandidat threshold sebuah fitur dihitung sekaligus lewat `bincount` dan
# `cumsum`. Tanpa keduanya, melatih satu pohon di 28.800 baris memakan menit.

# %%
sweep = []
for depth in (4, 6, 8, 10, 12, None):
    for leaf in (1, 5, 20, 50, 100):
        res = cross_validate(
            lambda d=depth, l=leaf: DecisionTreeCART(max_depth=d, min_samples_leaf=l),
            X, y, folds=FOLDS,
        )
        sweep.append({"max_depth": depth if depth else 99, "min_samples_leaf": leaf,
                      "cv_mean": res["cv_mean"], "cv_std": res["cv_std"]})
tabel = pd.DataFrame(sweep)
piv = tabel.pivot(index="max_depth", columns="min_samples_leaf", values="cv_mean")
print(piv.to_string(float_format=lambda v: f"{v:.5f}"))

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for leaf, grup in tabel.groupby("min_samples_leaf"):
    ax.plot(grup.max_depth, grup.cv_mean, "o-", label=f"min_samples_leaf={leaf}")
ax.set_xticks(sorted(tabel.max_depth.unique()),
              ["4", "6", "8", "10", "12", "tanpa\nbatas"])
ax.set_xlabel("max_depth")
ax.set_ylabel("macro F1, 5-fold CV")
ax.set_title("Daerah puncaknya datar, tetapi pohon tanpa batas jelas overfit")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Tiga hal terbaca dari tabel dan grafik ini.
#
# **`min_samples_leaf` adalah pengendali overfitting yang sesungguhnya, bukan
# `max_depth`.** Bacalah kolom `min_samples_leaf=1` dari atas ke bawah, skornya
# naik sampai kedalaman 8 lalu jatuh ke 0,837 saat kedalamannya dilepas. Lalu
# baca kolom `min_samples_leaf=50`, skornya naik terus dan justru **paling
# tinggi** saat kedalamannya dilepas. Begitu setiap daun diwajibkan berisi
# minimal 50 baris, pohonnya berhenti sendiri di kedalaman yang wajar dan batas
# kedalaman jadi hampir tidak berguna.
#
# **Puncaknya datar.** Lima konfigurasi teratas berkumpul dalam rentang 0,0017,
# padahal `cv_std` masing-masing sekitar 0,0025. Selisih sekecil itu lebih kecil
# daripada deraunya sendiri, jadi memilih di antara mereka berdasarkan desimal
# keempat tidak bisa dipertanggungjawabkan.
#
# **Ujung yang buruk memang benar-benar buruk.** Kedalaman 4 terlalu dangkal, dan
# pohon tanpa batas dengan `min_samples_leaf=1` jatuh ke 0,837 karena setiap daun
# berisi satu baris, yaitu menghafal data training beserta deraunya.

# %%
terbaik = tabel.sort_values(["cv_mean", "cv_std"], ascending=[False, True]).head(5)
print(terbaik.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# konfigurasi diambil langsung dari tabel, bukan diketik ulang, supaya notebook
# ini tidak bisa mengklaim angka yang tidak dihasilkannya sendiri
top = terbaik.iloc[0]
BEST_DEPTH = None if top.max_depth == 99 else int(top.max_depth)
BEST_LEAF = int(top.min_samples_leaf)
print(f"\ndipilih max_depth={BEST_DEPTH}, min_samples_leaf={BEST_LEAF}")

res_tree = cross_validate(
    lambda: DecisionTreeCART(max_depth=BEST_DEPTH, min_samples_leaf=BEST_LEAF),
    X, y, folds=FOLDS,
)
catat("CART", "sendiri", f"max_depth={BEST_DEPTH}, min_samples_leaf={BEST_LEAF}", res_tree)

# %% [markdown]
# ### Struktur pohon yang terbentuk
#
# Empat level teratas sudah cukup menceritakan apa yang dipelajari pohon.

# %%
pohon = DecisionTreeCART(max_depth=BEST_DEPTH, min_samples_leaf=BEST_LEAF).fit(X, y)
print(f"{pohon.n_nodes} node, {pohon.n_leaves} daun, kedalaman {pohon.depth}\n")
print(pohon.export_text(names, max_depth=3))

# %%
imp = pd.Series(pohon.feature_importances_, index=names).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.barh(range(8), imp.values[:8], color="#4c78a8")
ax.set_yticks(range(8), imp.index[:8])
ax.invert_yaxis()
ax.set_xlabel("total penurunan Gini, dinormalkan")
ax.set_title("Aturan gagal bayar menyumbang lebih dari separuh")
plt.tight_layout()
plt.show()
print(imp.head(8).to_string(float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# Split pertama pohon persis aturan yang ditemukan di EDA, dan pohon menemukannya
# sendiri tanpa diberi tahu. Fitur itu menyumbang lebih dari separuh seluruh
# penurunan Gini.
#
# Sumber Graphviz sengaja tidak ditulis dari sini. Grid di notebook ini tidak
# pernah memvariasikan `max_bins`, jadi pohon di atas bukan model final dan
# berkas dot yang lahir dari sini akan berbeda dari gambar di write-up. Berkas
# `results/tree_cart.dot` dibangkitkan dari `results/ml_final.json` lewat
# `python -m src.dtl_lr_svm.submit --export-dot`, sumber yang sama dengan
# `submission.csv`.

# %% [markdown]
# ## 2. Logistic Regression
#
# Standardisasi wajib, dan statistiknya dihitung dari fold training saja. Itu
# ditangani di dalam `cross_validate` lewat `standardize=True`, bukan diserahkan
# ke pemanggil, supaya kebocoran tidak mungkin terjadi karena lupa.
#
# Loss dihitung dalam bentuk `logaddexp(0, z) - y z`. Bentuk `log(sigmoid(z))`
# akan menghasilkan minus tak hingga di sini, karena fitur gagal bayar yang
# deterministik memang mendorong `z` tumbuh besar.

# %%
for nama, kw in [
    ("GD, tanpa bobot", dict(lr=0.5, n_iter=2000)),
    ("GD, class weight balanced", dict(lr=0.5, n_iter=2000, class_weight="balanced")),
    ("GD, L2 lambda=1e-4", dict(lr=0.5, n_iter=2000, lambda_=1e-4)),
    ("Adam", dict(lr=0.1, n_iter=2000, optimizer="adam")),
]:
    res = cross_validate(lambda kw=kw: LogisticRegressionScratch(tol=0, **kw),
                         X, y, folds=FOLDS, standardize=True)
    catat(nama, "sendiri", "LR " + ", ".join(f"{k}={v}" for k, v in kw.items()), res)

res_lr = cross_validate(lambda: LogisticRegressionScratch(lr=0.5, n_iter=2000, tol=0),
                        X, y, folds=FOLDS, standardize=True)

# %% [markdown]
# Keempatnya berimpit di 0,843 sampai 0,844. Class weight menaikkan macro F1
# sangat sedikit, dan itu konsisten dengan temuan EDA, ketidakseimbangan 3,5
# banding 1 sebagian besar semu sehingga tidak banyak yang perlu dikoreksi.
# Perhatikan threshold optimalnya bergeser jauh ke 0,7 saat class weight dipakai,
# karena bobotnya sudah menggeser probabilitas keluaran ke atas.

# %%
Xs = Standardizer().fit_transform(X)
gd = LogisticRegressionScratch(lr=0.5, n_iter=600, tol=0, trace=True).fit(Xs, y)
ad = LogisticRegressionScratch(lr=0.1, n_iter=600, optimizer="adam", tol=0, trace=True).fit(Xs, y)

# Kontur digambar pada bidang dua koefisien terkuat. Koordinat lain ditahan di
# nilai konvergennya, jadi ini irisan dua dimensi dari permukaan 15 dimensi yang
# sebenarnya, bukan permukaan loss yang utuh.
i_def = names.index("previous_loan_defaults_on_file=Yes")
i_pct = names.index("loan_percent_income")
jejak_gd = np.array([w[[i_def, i_pct]] for w, _ in gd.param_history_])
jejak_ad = np.array([w[[i_def, i_pct]] for w, _ in ad.param_history_])

lo = np.minimum(jejak_gd.min(0), jejak_ad.min(0))
hi = np.maximum(jejak_gd.max(0), jejak_ad.max(0))
pad = 0.15 * (hi - lo) + 0.05
sumbu_x = np.linspace(lo[0] - pad[0], hi[0] + pad[0], 60)
sumbu_y = np.linspace(lo[1] - pad[1], hi[1] + pad[1], 60)

w_tahan = gd.w.copy()
Z = np.empty((len(sumbu_y), len(sumbu_x)))
for r, wy in enumerate(sumbu_y):
    for c, wx in enumerate(sumbu_x):
        w = w_tahan.copy()
        w[i_def], w[i_pct] = wx, wy
        Z[r, c] = gd._loss(Xs, y, w, gd.b)

fig, ax = plt.subplots(figsize=(6.5, 3.0))
ax.plot(gd.loss_history_, color="#4c78a8", label="gradient descent, lr=0,5")
ax.plot(ad.loss_history_, color="#f58518", label="Adam, lr=0,1")
ax.set_xlabel("iterasi")
ax.set_ylabel("loss")
ax.set_title("Adam turun jauh lebih cepat, titik akhirnya nyaris sama")
ax.legend()
plt.tight_layout()
plt.show()

# Gambar berikut yang masuk ke write-up, jadi ukuran hurufnya sengaja dibesarkan
# supaya tetap terbaca setelah dikecilkan di PDF.
fig, ax = plt.subplots(figsize=(6.6, 2.3))
garis = ax.contour(sumbu_x, sumbu_y, Z, levels=10, linewidths=0.7, cmap="viridis")
ax.clabel(garis, inline=True, fontsize=7, fmt="%.2f")
ax.plot(jejak_gd[:, 0], jejak_gd[:, 1], color="#4c78a8", lw=1.6, label="gradient descent")
ax.plot(jejak_ad[:, 0], jejak_ad[:, 1], color="#f58518", lw=1.6, label="Adam")
ax.plot(*jejak_gd[0], "ko", ms=4)
ax.plot(*jejak_gd[-1], "k*", ms=9)
ax.plot(*jejak_ad[-1], "k*", ms=9)
ax.set_xlabel("w riwayat gagal bayar", fontsize=10)
ax.set_ylabel("w loan_percent_income", fontsize=9)
ax.tick_params(labelsize=9)
ax.legend(fontsize=9, loc="lower left", framealpha=0.9)
ax.grid(False)
plt.tight_layout()
fig.savefig(ROOT / "docs" / "lr_kontur.png", dpi=200)
plt.show()
print(f"loss akhir GD {gd.loss_history_[-1]:.6f}, Adam {ad.loss_history_[-1]:.6f}")
print(f"GD monoton turun: {bool(np.all(np.diff(gd.loss_history_) <= 1e-12))}")
print(f"600 iterasi berakhir di w gagal bayar {jejak_gd[-1, 0]:.3f} untuk GD "
      f"dan {jejak_ad[-1, 0]:.3f} untuk Adam")

# %% [markdown]
# Kurva GD turun monoton, yang berarti learning rate-nya tidak kebesaran. Adam
# mencapai loss yang sama dalam sekitar seperlima iterasi, tetapi macro F1 CV
# keduanya praktis identik. Optimizer yang lebih pintar mempercepat konvergensi,
# bukan menaikkan mutu model, karena keduanya menuju minimum yang sama pada
# persoalan yang cembung ini.
#
# Panel kanan menunjukkan kenapa. Lembahnya sangat panjang di arah koefisien
# gagal bayar, karena fitur itu memisahkan sempurna sehingga menambah besar
# koefisiennya terus menurunkan loss walau makin sedikit. Kedua lintasan berangkat
# dari nol, menuruni sisi yang curam lebih dulu, lalu merayap di sepanjang dasar
# lembah. Dalam jumlah iterasi yang sama Adam merayap jauh lebih jauh, dan itulah
# selisih yang terbaca di panel kiri.

# %%
lr_penuh = LogisticRegressionScratch(lr=0.5, n_iter=2000, tol=0).fit(Xs, y)
koef = pd.Series(lr_penuh.w, index=names).sort_values(key=abs, ascending=False)
print(koef.to_string(float_format=lambda v: f"{v: .4f}"))

# %% [markdown]
# Koefisien terbesar sejauh ini adalah fitur gagal bayar, dengan tanda negatif
# yang kuat. Itu memang seharusnya, dan alasan `lambda_` dibiarkan sangat kecil.
# Meregularisasinya habis justru akan merusak satu-satunya aturan yang pasti
# benar di dataset ini.

# %% [markdown]
# ## 3. SVM, solver Pegasos
#
# Bentuk primal diselesaikan dengan sub-gradient descent. SMO pada bentuk dual
# butuh sekitar 250 baris dengan kondisi KKT dan box constraint yang harus
# dijaga, sedangkan Pegasos sekitar 40 baris dan biayanya linear. Untuk kernel
# linear di 28.800 baris, selisih hasilnya tidak sepadan dengan selisih risikonya.
#
# Label diubah ke -1 dan +1 di dalam `fit`. Ini bug nomor satu implementasi SVM,
# dan ada assert khusus untuknya di self-check `svm.py`.

# %%
for lam in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
    for ep in (10, 20):
        res = cross_validate(lambda lam=lam, ep=ep: LinearSVMPegasos(lambda_=lam, epochs=ep),
                             X, y, folds=FOLDS, standardize=True)
        c = 1.0 / (lam * len(X) * 0.8)
        catat(f"Pegasos lambda={lam:g} epochs={ep}", "sendiri",
              f"lambda={lam:g}, epochs={ep}", res, catatan=f"C setara ~{c:.3g}")

res_svm = cross_validate(lambda: LinearSVMPegasos(lambda_=1e-3, epochs=20),
                         X, y, folds=FOLDS, standardize=True)

# %% [markdown]
# `lambda` kecil justru memburuk dan variansinya melebar. Itu wajar, `lambda`
# masuk ke learning rate lewat `eta_t = 1 / (lambda t)`, jadi `lambda` kecil
# berarti langkah awal yang sangat besar dan konvergensi yang lebih berisik
# dengan jumlah epoch yang sama. Menaikkan epoch dari 10 ke 20 memperbaiki kasus
# `lambda` kecil dan hampir tidak berpengaruh pada `lambda` besar, yang
# memperkuat penjelasan itu.
#
# Hubungan dengan sklearn, `C` kira-kira sama dengan `1 / (lambda n)`. Untuk
# `lambda = 1e-3` di 23.040 baris training per fold, itu sekitar `C = 0,043`.

# %%
sv = LinearSVMPegasos(lambda_=1e-3, epochs=20).fit(Xs, y)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(range(1, len(sv.objective_history_) + 1), sv.objective_history_, "o-")
ax.set_xlabel("epoch")
ax.set_ylabel("(lambda/2)||w||^2 + rata-rata hinge loss")
ax.set_title(f"Fungsi tujuan primal turun dan mendatar, {sv.n_steps_} langkah")
plt.tight_layout()
plt.show()
print(f"objective {sv.objective_history_[0]:.5f} -> {sv.objective_history_[-1]:.5f}")
print(f"||w|| = {np.linalg.norm(sv.w):.4f}, b = {sv.b:.4f}, "
      f"C setara {sv.equivalent_C(len(X)):.4g}")

# %% [markdown]
# ## 4. Ketiganya berdampingan

# %%
ringkas = pd.DataFrame([
    {"model": "Decision Tree CART", "cv_mean": res_tree["cv_mean"],
     "cv_std": res_tree["cv_std"], "threshold": res_tree["threshold"],
     "fit_s": res_tree["fit_time"]},
    {"model": "Logistic Regression", "cv_mean": res_lr["cv_mean"],
     "cv_std": res_lr["cv_std"], "threshold": res_lr["threshold"],
     "fit_s": res_lr["fit_time"]},
    {"model": "SVM Pegasos", "cv_mean": res_svm["cv_mean"],
     "cv_std": res_svm["cv_std"], "threshold": res_svm["threshold"],
     "fit_s": res_svm["fit_time"]},
])
print(ringkas.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# %%
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(ringkas.model, ringkas.cv_mean, yerr=ringkas.cv_std, capsize=5,
       color=["#f58518", "#4c78a8", "#54a24b"])
for i, v in enumerate(ringkas.cv_mean):
    ax.text(i, v + 0.004, f"{v:.4f}", ha="center")
ax.set_ylim(0.80, 0.90)
ax.set_ylabel("macro F1, 5-fold CV")
ax.set_title("Pohon unggul sekitar 0,03 dari kedua model linear")
plt.tight_layout()
plt.show()

# %% [markdown]
# Pohon menang sekitar 0,03, dan selisih itu jauh lebih besar daripada `cv_std`
# mana pun, jadi bukan derau. Penyebabnya terlihat di EDA. Batas keputusan pada
# `loan_percent_income` dan `loan_int_rate` tidak berupa hyperplane, dan
# interaksi antar fitur seperti "cicilan besar hanya bermasalah bila pendapatan
# kecil" hanya bisa dinyatakan model linear kalau sukunya dibuat manual.
#
# LR dan SVM sendiri berimpit di 0,843 sampai 0,844. Itu juga wajar, keduanya
# adalah classifier linear pada fitur yang sama dan hanya berbeda fungsi loss,
# log loss lawan hinge loss. Ketika sebaran kelasnya bertindihan berat seperti
# di sini, kedua loss itu menghasilkan hyperplane yang hampir sama.

# %% [markdown]
# ## 5. Perbandingan dengan scikit-learn
#
# Dijalankan pada indeks fold yang persis sama dan hyperparameter yang disamakan
# sebisa mungkin. Yang menarik bukan tabelnya, melainkan penjelasan selisihnya.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


class Bungkus:
    """Adaptor agar model sklearn punya `predict_proba(X) -> (n,)` seperti harness.

    `LinearSVC` tidak punya `predict_proba`, jadi `decision_function`-nya
    dilewatkan sigmoid. Transformasinya monoton naik sehingga peringkat sampel
    tidak berubah dan macro F1 setelah threshold tuning tidak terpengaruh, dan
    skor 0 pada margin jadi tepat memetakan ke probabilitas 0,5.
    """

    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, y)
        return self

    def predict_proba(self, X):
        if hasattr(self.est, "predict_proba"):
            return self.est.predict_proba(X)[:, 1]
        return 1.0 / (1.0 + np.exp(-self.est.decision_function(X)))


banding = []
pasangan = [
    ("Decision Tree", "CART sendiri", res_tree, False,
     lambda: Bungkus(DecisionTreeClassifier(
         criterion="gini", max_depth=BEST_DEPTH, min_samples_leaf=BEST_LEAF,
         random_state=42))),
    ("Logistic Regression", "GD sendiri", res_lr, True,
     # C besar berarti regularisasi L2 yang sangat lemah, menyamai lambda_ = 0
     # pada implementasi sendiri
     lambda: Bungkus(LogisticRegression(C=1e4, max_iter=2000))),
    ("SVM linear", "Pegasos sendiri", res_svm, True,
     lambda: Bungkus(LinearSVC(C=1.0 / (1e-3 * len(X) * 0.8), max_iter=5000))),
]
for nama, label_sendiri, res_sendiri, std, buat in pasangan:
    res_sk = cross_validate(buat, X, y, folds=FOLDS, standardize=std)
    catat(f"{nama} sklearn", "sklearn", "pembanding", res_sk)
    banding.append({
        "model": nama,
        "sendiri": res_sendiri["cv_mean"], "sendiri_std": res_sendiri["cv_std"],
        "sklearn": res_sk["cv_mean"], "sklearn_std": res_sk["cv_std"],
        "selisih": res_sendiri["cv_mean"] - res_sk["cv_mean"],
        "fit_sendiri_s": res_sendiri["fit_time"], "fit_sklearn_s": res_sk["fit_time"],
    })

banding = pd.DataFrame(banding)
print(banding.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
xi = np.arange(len(banding))
ax.bar(xi - 0.19, banding.sendiri, 0.38, yerr=banding.sendiri_std, capsize=4,
       label="implementasi sendiri", color="#f58518")
ax.bar(xi + 0.19, banding.sklearn, 0.38, yerr=banding.sklearn_std, capsize=4,
       label="scikit-learn", color="#4c78a8")
ax.set_xticks(xi, banding.model)
ax.set_ylim(0.80, 0.90)
ax.set_ylabel("macro F1, 5-fold CV")
ax.set_title("Selisihnya di bawah 0,005 pada ketiga model")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Kenapa selisihnya sebesar itu dan bukan nol
#
# **Decision tree.** Selisih terbesar datang dari pencarian kandidat threshold.
# `DecisionTreeClassifier` mengevaluasi setiap titik tengah antara nilai unik
# yang berurutan, sedangkan implementasi ini membatasi diri pada 63 quantile bin
# per fitur. Threshold optimal versi sendiri karenanya selalu sedikit meleset
# dari optimal versi sklearn. Harganya kecil dan disengaja, imbalannya pencarian
# split yang bisa dilakukan dengan satu `cumsum` per fitur per node. Sisanya
# datang dari tie-breaking, sklearn mengacak urutan fitur saat skornya seri
# sedangkan implementasi ini selalu mengambil indeks fitur terkecil.
#
# **Logistic Regression.** Persoalannya cembung, jadi keduanya menuju minimum
# yang sama dan selisihnya tinggal soal seberapa dekat masing-masing berhenti.
# sklearn memakai LBFGS, yaitu metode kuasi-Newton yang memanfaatkan kelengkungan,
# sedangkan implementasi ini full-batch gradient descent dengan learning rate
# tetap. Untuk mencapai loss yang sama, GD butuh jauh lebih banyak iterasi, dan
# itu terlihat di waktu fit.
#
# **SVM.** Ini selisih yang paling bisa dijelaskan. `LinearSVC` memakai LIBLINEAR
# dengan dual coordinate descent yang menyelesaikan persoalan sampai kriteria
# konvergensi terpenuhi. Pegasos adalah metode stokastik dengan jumlah langkah
# tetap, yaitu 20 epoch, dan berhenti karena kehabisan langkah, bukan karena
# konvergen. Menambah epoch mempersempit selisihnya, seperti terlihat pada sweep
# di bagian 3.
#
# Pola umumnya sama untuk ketiganya. Implementasi sendiri kalah tipis karena
# masing-masing menukar sedikit ketepatan dengan kesederhanaan, dan pada dataset
# ini harganya di bawah 0,005 macro F1.

# %% [markdown]
# ## 6. Ringkasan
#
# Seluruh angka di notebook ini juga tercatat di `results/ml_experiments.csv`
# lengkap dengan waktu, supaya bisa disandingkan dengan skor leaderboard nanti.

# %%
semua = pd.DataFrame(hasil).sort_values("cv_mean", ascending=False)
print(semua.head(12).to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# %% [markdown]
# Kandidat model final adalah **Decision Tree CART**. Keunggulannya sekitar 0,03
# atas kedua model linear jauh melampaui `cv_std` mana pun, jadi bukan kebetulan
# pembagian fold.
#
# Satu hal yang perlu dipegang saat menyubmit. Public leaderboard dihitung dari
# 30% test, sekitar 2.160 baris, dan pada ukuran itu simpangan baku macro F1
# sekitar 0,008. Artinya model dengan kemampuan sebenarnya 0,872 bisa muncul di
# mana saja antara 0,854 dan 0,885 murni karena keberuntungan sampel. Pemilihan
# model dilakukan berdasarkan CV di 28.800 baris, bukan berdasarkan skor publik.
