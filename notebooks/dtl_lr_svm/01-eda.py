"""Notebook EDA kompetisi ai-lab-recruitment-task-2 (format jupytext percent).

Dikonversi menjadi .ipynb dengan
    jupytext --to notebook --execute 01-eda.py
"""
# %% [markdown]
# # EDA, Loan Approval Prediction
#
# Al Farabi (13524086)
#
# Kompetisi `ai-lab-recruitment-task-2`, metrik macro F1, submission berisi
# `person_id` dan `loan_status` bernilai 0 atau 1.
#
# Tujuan notebook ini bukan menemukan sebanyak mungkin grafik, melainkan menjawab
# satu pertanyaan yang menentukan seluruh strategi pemodelan, yaitu di mana
# sebenarnya letak kesulitan persoalan ini.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
while not (ROOT / "data").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.dtl_lr_svm.preprocessing import CAT_COLS, NUM_COLS, TARGET, load_raw

plt.rcParams["figure.figsize"] = (7, 3.6)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

train, test, sample = load_raw(ROOT / "data")
print(f"train {train.shape}, test {test.shape}, sample_submission {sample.shape}")

# %% [markdown]
# ## 1. Ukuran data sebenarnya berbeda dari deskripsi kompetisi
#
# Halaman kompetisi menyebut 36.000 baris train, 9.000 baris test, dan sebaran
# kelas 28.000 lawan 8.000. Berkas yang tersedia berisi angka lain, tepatnya 80%
# dari itu. Rasio ketidakseimbangannya sama, 3,5 banding 1. Angka di berkas yang
# dipakai.

# %%
kelas = train[TARGET].value_counts().sort_index()
print(f"baris train {len(train)}, kata deskripsi 36000")
print(f"baris test  {len(test)}, kata deskripsi 9000")
print(f"sebaran kelas {kelas.tolist()}, kata deskripsi [28000, 8000]")
print(f"rasio {kelas[0] / kelas[1]:.2f} banding 1")
print(f"missing value train {int(train.isna().sum().sum())}, "
      f"test {int(test.isna().sum().sum())}")
print(f"baris duplikat {int(train.drop(columns='person_id').duplicated().sum())}")

# %%
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.bar(["ditolak (0)", "disetujui (1)"], kelas.values, color=["#4c78a8", "#f58518"])
for i, v in enumerate(kelas.values):
    ax.text(i, v, f"{v}\n{v / len(train):.1%}", ha="center", va="bottom")
ax.set_ylim(0, kelas.max() * 1.18)
ax.set_ylabel("banyaknya baris")
ax.set_title("Sebaran target, 3,5 banding 1")
plt.tight_layout()
plt.show()

# %% [markdown]
# Ketidakseimbangan 3,5 banding 1 masih tergolong ringan. Yang lebih penting,
# sebentar lagi akan terlihat bahwa ketidakseimbangan ini sebagian besar semu.

# %% [markdown]
# ## 2. Temuan yang menentukan segalanya
#
# `previous_loan_defaults_on_file` bukan sekadar fitur kuat. Nilainya `Yes`
# berarti pinjaman **selalu** ditolak, tanpa kecuali, di seluruh 14.629 baris.

# %%
rate = train.groupby("previous_loan_defaults_on_file")[TARGET].agg(["size", "sum", "mean"])
rate.columns = ["baris", "disetujui", "tingkat_persetujuan"]
print(rate.to_string())

# %%
fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.bar(rate.index, rate["tingkat_persetujuan"], color=["#f58518", "#4c78a8"])
for i, (v, n) in enumerate(zip(rate["tingkat_persetujuan"], rate["baris"])):
    ax.text(i, v + 0.012, f"{v:.1%}\nn={n}", ha="center")
ax.set_ylim(0, 0.55)
ax.set_ylabel("tingkat persetujuan")
ax.set_xlabel("previous_loan_defaults_on_file")
ax.set_title("Nilai Yes tidak pernah disetujui, satu pun tidak")
plt.tight_layout()
plt.show()

# %% [markdown]
# Konsekuensinya besar sekali.
#
# Setengah dataset, 14.629 dari 28.800 baris, bisa diprediksi dengan pasti tanpa
# model apa pun. Persoalan sebenarnya hanya ada di subset `No`, dan subset itu
# justru **hampir seimbang**, 45,2% disetujui. Jadi ketidakseimbangan 3,5 banding
# 1 yang terlihat di permukaan sebagian besar cuma efek dari aturan default ini.
#
# Untuk tiap model.
#
# - Decision tree akan menemukan aturan ini sendiri sebagai split pertama.
# - Logistic Regression dan SVM perlu fitur ini di-encode biner, dan koefisiennya
#   akan besar. Itu wajar, jangan diregularisasi habis.
# - Membuat dua model terpisah untuk `Yes` dan `No` secara teknis bukan ensemble,
#   tetapi tidak dilakukan karena satu model tunggal sudah bisa mempelajarinya
#   sendiri.

# %%
sub = train[train.previous_loan_defaults_on_file == "No"]
print(f"subset yang sebenarnya sulit: {len(sub)} baris, "
      f"{sub[TARGET].mean():.1%} disetujui, rasio "
      f"{(1 - sub[TARGET].mean()) / sub[TARGET].mean():.2f} banding 1")

# %% [markdown]
# ## 3. Kekuatan fitur numerik
#
# Korelasi Pearson terhadap target. Dua fitur menonjol, sisanya lemah.

# %%
kor = train[NUM_COLS].corrwith(train[TARGET]).sort_values(key=abs, ascending=False)
print(kor.to_string(float_format=lambda v: f"{v: .3f}"))

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))
warna = ["#f58518" if abs(v) > 0.1 else "#b0b0b0" for v in kor.values]
ax.barh(range(len(kor)), kor.values, color=warna)
ax.set_yticks(range(len(kor)), kor.index)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("korelasi terhadap loan_status")
ax.set_title("Hanya dua fitur numerik yang berkorelasi kuat")
plt.tight_layout()
plt.show()

# %% [markdown]
# `credit_score` praktis tidak berkorelasi sama sekali, padahal secara intuisi
# skor kredit seharusnya jadi penentu utama persetujuan pinjaman. Ini layak
# ditelusuri, jadi digambar terpisah di bagian 5.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, kol in zip(axes, ["loan_percent_income", "loan_int_rate"]):
    bins = np.linspace(train[kol].min(), train[kol].quantile(0.995), 45)
    for kls, nama, c in [(0, "ditolak", "#4c78a8"), (1, "disetujui", "#f58518")]:
        ax.hist(train.loc[train[TARGET] == kls, kol], bins=bins, density=True,
                alpha=0.6, label=nama, color=c)
    ax.set_xlabel(kol)
    ax.set_ylabel("kerapatan")
    ax.legend()
axes[0].set_title("Cicilan besar justru lebih sering disetujui")
axes[1].set_title("Suku bunga tinggi lebih sering disetujui")
plt.tight_layout()
plt.show()

# %% [markdown]
# Arahnya berlawanan dengan dugaan awam. Rasio cicilan terhadap pendapatan yang
# tinggi dan suku bunga yang tinggi justru berasosiasi dengan persetujuan.
# Penjelasan yang masuk akal, keduanya adalah hasil keputusan pemberi pinjaman,
# bukan sifat pemohon. Pinjaman berisiko yang tetap disetujui diberi bunga lebih
# tinggi, jadi bunga tinggi menandakan pinjamannya memang jadi diberikan.
#
# Perhatikan juga sebarannya bertindihan berat dan pemisahnya tidak berupa satu
# garis. Ini alasan pertama kenapa pohon diperkirakan mengungguli model linear.

# %% [markdown]
# ## 4. Fitur kategorikal

# %%
for kol in CAT_COLS + ["person_gender"]:
    r = train.groupby(kol)[TARGET].agg(["size", "mean"])
    r.columns = ["baris", "tingkat_persetujuan"]
    print(r.sort_values("tingkat_persetujuan", ascending=False).to_string(), "\n")

# %%
r = (train.groupby("person_home_ownership")[TARGET].agg(["size", "mean"])
     .sort_values("mean", ascending=False))
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.bar(r.index, r["mean"], color="#4c78a8")
for i, (v, n) in enumerate(zip(r["mean"], r["size"])):
    ax.text(i, v + 0.008, f"{v:.1%}\nn={n}", ha="center", fontsize=8)
ax.set_ylim(0, r["mean"].max() * 1.3)
ax.set_ylabel("tingkat persetujuan")
ax.set_title("Penyewa jauh lebih sering disetujui daripada pemilik rumah")
plt.tight_layout()
plt.show()

# %% [markdown]
# Rentangnya lebar, dari 7,6% pada OWN sampai 35,4% pada OTHER, jadi fitur ini
# informatif. `person_gender` sebaliknya, kedua kelompoknya nyaris identik,
# sehingga hampir tidak menyumbang apa-apa.

# %% [markdown]
# ## 5. credit_score, fitur yang mengecewakan
#
# Boxplot per kelas untuk memastikan korelasi -0,005 tadi bukan artefak
# hubungan yang tidak linear.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].boxplot([train.loc[train[TARGET] == k, "credit_score"] for k in (0, 1)],
                tick_labels=["ditolak", "disetujui"], showfliers=False)
axes[0].set_ylabel("credit_score")
axes[0].set_title("Sebaran kedua kelas nyaris berimpit")

bins = pd.qcut(train.credit_score, 10, duplicates="drop")
per_bin = train.groupby(bins, observed=True)[TARGET].mean()
axes[1].plot(range(len(per_bin)), per_bin.values, "o-", color="#f58518")
axes[1].set_xlabel("desil credit_score, rendah ke tinggi")
axes[1].set_ylabel("tingkat persetujuan")
axes[1].set_ylim(0, max(0.35, per_bin.max() * 1.2))
axes[1].set_title("Datar juga per desil, jadi bukan soal linearitas")
plt.tight_layout()
plt.show()

print(train.groupby(TARGET)["credit_score"].describe()[["mean", "50%", "std"]].to_string())

# %% [markdown]
# Rata-rata kedua kelas berbeda kurang dari satu poin dan bentuk sebarannya sama.
# Tingkat persetujuan per desil juga datar, jadi ini bukan sekadar hubungan yang
# tidak linear, fitur ini memang tidak membawa informasi tentang target di
# dataset ini. Kemungkinan besar karena `previous_loan_defaults_on_file` sudah
# menyerap seluruh sinyal riwayat kredit yang relevan.

# %% [markdown]
# ## 6. Train dan test berasal dari sebaran yang sama
#
# Kalau ada pergeseran sebaran, skor CV tidak akan bisa dipercaya sebagai
# perkiraan skor leaderboard. Diperiksa dengan selisih rata-rata setiap fitur
# numerik, dinyatakan dalam satuan simpangan baku train.

# %%
geser = pd.DataFrame({
    "mean_train": train[NUM_COLS].mean(),
    "mean_test": test[NUM_COLS].mean(),
})
geser["selisih_sd"] = (geser.mean_test - geser.mean_train) / train[NUM_COLS].std()
print(geser.to_string(float_format=lambda v: f"{v: .4f}"))
print(f"\npergeseran terbesar {geser.selisih_sd.abs().max():.4f} simpangan baku")

# %% [markdown]
# Pergeseran terbesarnya jauh di bawah 0,05 simpangan baku, jadi tidak ada
# distribution shift yang perlu dikhawatirkan. Skor 5-fold CV di 28.800 baris
# adalah perkiraan yang jauh lebih dapat dipercaya daripada public leaderboard
# yang cuma dihitung dari sekitar 2.160 baris.

# %% [markdown]
# ## 7. Lima temuan
#
# 1. **Berkasnya berisi 28.800 baris train dan 7.200 baris test**, bukan 36.000
#    dan 9.000 seperti tertulis di deskripsi kompetisi. Rasio kelasnya tetap 3,5
#    banding 1. Datanya bersih, tanpa missing value maupun duplikat.
# 2. **`previous_loan_defaults_on_file = Yes` selalu berarti ditolak**, di seluruh
#    14.629 baris tanpa kecuali. Setengah dataset bisa diputuskan tanpa model.
# 3. **Persoalan sebenarnya hanya ada di subset `No`**, dan subset itu hampir
#    seimbang dengan 45,2% disetujui. Ketidakseimbangan yang terlihat di
#    permukaan sebagian besar semu, sehingga penanganan imbalance yang agresif
#    seperti oversampling tidak diperlukan.
# 4. **Setelah aturan default, fitur terkuat adalah `loan_percent_income` dan
#    `loan_int_rate`**, keduanya dengan arah yang berlawanan dengan dugaan awam
#    karena keduanya mencerminkan keputusan pemberi pinjaman, bukan sifat
#    pemohon. Sebarannya bertindihan berat dan batasnya tidak berupa garis lurus.
# 5. **`credit_score` tidak membawa informasi apa pun**, korelasi -0,005 dan
#    datar per desil. Fitur yang secara intuisi paling penting ternyata sudah
#    tergantikan seluruhnya oleh riwayat gagal bayar.
#
# Kesimpulan strategisnya, persoalan ini lebih mudah daripada kelihatannya karena
# separuh data deterministik, tetapi sisanya sulit ditembus model linear karena
# batas keputusannya bukan hyperplane. Model yang diperkirakan menang adalah
# decision tree, dan itulah yang diuji di notebook berikutnya.
