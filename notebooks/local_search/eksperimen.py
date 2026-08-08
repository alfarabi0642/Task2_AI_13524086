"""Notebook eksperimen Local Search (format jupytext percent).

Dikonversi menjadi .ipynb dengan
    jupytext --to notebook --execute eksperimen.py
"""
# %% [markdown]
# # Eksperimen Local Search, Penjadwalan Ujian Akhir Semester
#
# Al Farabi (13524086)
#
# Notebook ini menjalankan skema eksperimen yang diminta pada dokumen spesifikasi.
# Perhitungan beratnya ada di `src/local_search/experiments.py` dan hasilnya
# disimpan sebagai CSV di `results/`, jadi notebook ini cukup membaca CSV dan
# tidak perlu menjalankan ulang semuanya setiap kali dibuka.
#
# Untuk membangkitkan ulang seluruh CSV, jalankan dari akar repository
#
# ```
# python -m src.local_search.experiments
# ```
#
# Seluruh angka di bawah berasal dari instance `medium` dengan 10 seed berbeda.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
while not (ROOT / "instances").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.local_search.experiments import summarise
from src.local_search.problem import load_instance

RES = ROOT / "results"
inst = load_instance(ROOT / "instances" / "medium.json")
print(inst.describe())
print(f"solusi rujukan h* = {inst.reference_h:.2f}")
print(f"feasible bila h > {-inst.W_hard:.1f}")

# %% [markdown]
# ## 1. Perbandingan utama
#
# Setiap algoritma dijalankan 10 kali dengan seed 0 sampai 9.
#
# Perhatikan bahwa rata-rata bukan ukuran yang tepat di sini. Sebuah run yang
# gagal mencapai feasible bernilai sekitar -100.000 sementara run yang berhasil
# bernilai sekitar -1.300, jadi satu kegagalan saja sudah menarik rata-rata jauh
# ke bawah. Median dan banyaknya run yang feasible lebih menggambarkan keadaan
# sebenarnya.

# %%
main = pd.read_csv(RES / "exp_main.csv")
g = main.groupby("algoritma", sort=False)
ringkas = pd.DataFrame({
    "run": g.size(),
    "median h": g["h_akhir"].median().round(2),
    "h terbaik": g["h_akhir"].max().round(2),
    "feasible": g["feasible"].sum().astype(str) + "/10",
    "mean iterasi": g["iterasi"].mean().round(0),
    "mean durasi (s)": g["durasi"].mean().round(2),
})
ringkas

# %% [markdown]
# Simulated Annealing paling sering berhasil, disusul Random Restart. Kedua
# varian Hill-Climbing dasar hampir selalu gagal karena berhenti di local maximum
# pertama yang ditemuinya.
#
# Yang menarik, di antara run yang berhasil, selisih kualitas antar algoritma
# tipis sekali. Artinya perbedaan utamanya bukan pada seberapa bagus solusi yang
# ditemukan, melainkan pada seberapa sering algoritma tersebut berhasil menemukan
# solusi sama sekali.

# %%
feas = main[main.feasible]
pd.DataFrame({
    "run feasible": feas.groupby("algoritma", sort=False).size(),
    "median h": feas.groupby("algoritma", sort=False)["h_akhir"].median().round(2),
    "h terbaik": feas.groupby("algoritma", sort=False)["h_akhir"].max().round(2),
})

# %% [markdown]
# ## 2. Sebaran hasil antar seed
#
# Boxplot di bawah menunjukkan hal yang tidak terlihat dari satu angka rata-rata,
# yaitu seberapa besar variasi hasil antar run.

# %%
fig, ax = plt.subplots(figsize=(10, 5))
urut = list(ringkas.index)
ax.boxplot([main[main.algoritma == a]["h_akhir"] for a in urut], tick_labels=urut)
ax.axhline(inst.reference_h, ls="--", lw=1, color="grey",
           label=f"solusi rujukan h* = {inst.reference_h:.0f}")
ax.axhline(-inst.W_hard, ls=":", lw=1, color="crimson",
           label=f"ambang feasible = {-inst.W_hard:.0f}")
ax.set_yscale("symlog")
ax.set_ylim(top=0)
ax.set_ylabel("state value h (symlog)")
ax.set_title("Sebaran h akhir, instance medium, 10 seed")
ax.tick_params(axis="x", rotation=20)
ax.legend(fontsize=8)
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(RES / "fig_boxplot.png", dpi=150)

# %% [markdown]
# ## 3. Objective function terhadap iterasi
#
# Kurva diambil dari run dengan hasil median untuk setiap algoritma. Sumbu-x
# memakai skala log karena panjang run berbeda tiga orde besaran, dari sekitar 50
# iterasi untuk Steepest-Ascent sampai sekitar 44.000 untuk Simulated Annealing.

# %%
hist = pd.read_csv(RES / "exp_histories.csv", index_col="iterasi")
fig, ax = plt.subplots(figsize=(10, 5.5))
# Steepest dan Sideways menghasilkan kurva yang persis sama pada run median, jadi
# salah satunya digambar putus-putus dan lebih tebal supaya keduanya tetap terlihat.
gaya = {"Steepest-Ascent HC": dict(lw=2.6, ls=(0, (6, 4)), alpha=.9)}
for col in hist.columns:
    ser = hist[col].dropna()
    ax.plot(ser.index + 1, ser.values, label=col, **gaya.get(col, dict(lw=1.2)))
ax.axhline(inst.reference_h, ls="--", lw=1, color="grey", label="solusi rujukan")
ax.set_xscale("log")
ax.set_yscale("symlog")
ax.set_ylim(top=0)
ax.set_xlabel("iterasi (skala log)")
ax.set_ylabel("state value h (symlog, makin tinggi makin baik)")
ax.set_title("Perbandingan enam algoritma, instance medium, run median")
ax.legend(fontsize=8)
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(RES / "fig_history.png", dpi=150)

# %% [markdown]
# Kurva Steepest-Ascent digambar putus-putus karena pada run median hasilnya
# persis menimpa kurva Sideways Move.
#
# Bentuk kurva Random Restart bergerigi karena history-nya adalah sambungan dari
# beberapa kali restart. Setiap restart dimulai dari state acak baru, jadi
# penurunan tajamnya memang seharusnya ada dan bukan tanda kesalahan.

# %% [markdown]
# ## 4. Metrik khusus per algoritma

# %%
sw = main[main.algoritma == "Sideways Move HC"][["seed", "sideways_used", "iterasi", "h_akhir"]]
st = main[main.algoritma == "Steepest-Ascent HC"][["seed", "iterasi", "h_akhir"]]
banding = sw.merge(st, on="seed", suffixes=(" sideways", " steepest"))
print("Sideways Move dibanding Steepest-Ascent")
print(banding.to_string(index=False))
print(f"\nseed yang benar-benar memakai sideways move: "
      f"{int((banding['sideways_used'] > 0).sum())} dari 10")

# %% [markdown]
# Hanya satu seed yang menemui wilayah datar. Pada seed itu sideways move terpakai
# sampai batas 100 dan memang memperbaiki hasil. Pada sembilan seed lainnya tidak
# ada satu pun successor yang bernilai sama dengan current state, sehingga
# Sideways Move berhenti di titik yang sama persis dengan Steepest-Ascent.
#
# Penyebabnya ada pada objective function. Suku H4, S1, dan S2 dibobot dengan
# banyaknya mahasiswa yang terdampak, sehingga nilai h sangat beragam dan nilai
# kembar persis nyaris tidak pernah muncul. Ini kebalikan dari n-queens, di mana h
# hanya berupa cacah bilangan bulat kecil sehingga nilai kembar melimpah dan
# sideways move memberi lonjakan keberhasilan yang besar.

# %%
rr = main[main.algoritma == "Random Restart HC"]
print("Random Restart")
print(rr[["seed", "n_restart", "iters_per_restart", "feasible", "h_akhir"]].to_string(index=False))
print(f"\nrata-rata restart: {rr.n_restart.mean():.1f}")

sa = main[main.algoritma == "Simulated Annealing"]
print("\nSimulated Annealing")
print(sa[["seed", "T0", "stuck_count", "iterasi", "feasible", "h_akhir"]].round(2).to_string(index=False))

# %% [markdown]
# `stuck_count` adalah banyaknya move memburuk yang diterima, yaitu berapa kali
# algoritma memilih keluar dari local optimum. Nilainya beberapa ribu, jadi
# mekanisme inilah yang membedakan Simulated Annealing dari Stochastic
# Hill-Climbing yang tidak pernah menerima move memburuk.

# %%
acc = pd.read_csv(RES / "exp_sa_acceptance.csv", index_col="iterasi")["move_probability"]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(acc.index, acc.values, lw=.4, alpha=.4, color="tab:blue")
k = max(1, len(acc) // 100)
ax.plot(np.arange(len(acc) - k + 1), np.convolve(acc, np.ones(k) / k, mode="valid"),
        lw=1.8, color="tab:red", label=f"rerata bergerak ({k})")
ax.set_xlabel("iterasi, hanya move yang memburuk")
ax.set_ylabel(r"move probability $e^{\Delta E / T}$")
ax.set_title("Simulated Annealing, peluang menerima move memburuk meluruh seiring pendinginan")
ax.legend(fontsize=8)
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(RES / "fig_sa_acceptance.png", dpi=150)

# %% [markdown]
# ## 5. Studi parameter Genetic Algorithm
#
# Dua arah percobaan sesuai skema eksperimen. Arah pertama mengunci ukuran
# populasi lalu memvariasikan banyaknya generasi, arah kedua sebaliknya. Setiap
# konfigurasi dijalankan tiga kali.

# %%
par = pd.read_csv(RES / "exp_ga_param.csv")
for studi, sub in par.groupby("studi", sort=False):
    gg = sub.groupby("variasi", sort=False)
    tabel = pd.DataFrame({
        "median h": gg["h_akhir"].median().round(2),
        "h terbaik": gg["h_akhir"].max().round(2),
        "feasible": gg["feasible"].sum().astype(str) + "/3",
        "durasi (s)": gg["durasi"].mean().round(1),
    })
    print(f"\n{studi}, kontrol {sub.kontrol.iloc[0]}")
    print(tabel.to_string())

# %% [markdown]
# Banyaknya generasi berpengaruh besar dan arahnya searah. Pada 500 generasi tidak
# ada satu pun run yang feasible, dan hasilnya baru membaik tajam di 2000 generasi.
#
# Ukuran populasi justru tidak searah. Populasi 100 memberi hasil terbaik,
# sedangkan 50 dan 300 sama-sama lebih buruk. Populasi 300 melakukan tiga kali
# lebih banyak evaluasi daripada populasi 100 pada jumlah generasi yang sama,
# tetapi hasilnya tetap lebih buruk. Penjelasannya ada di bagian berikutnya.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (studi, sub) in zip(axes, par.groupby("studi", sort=False)):
    lab = list(sub.variasi.unique())
    ax.boxplot([sub[sub.variasi == v]["h_akhir"] for v in lab], tick_labels=lab)
    ax.axhline(-inst.W_hard, ls=":", lw=1, color="crimson")
    ax.set_yscale("symlog")
    ax.set_ylim(top=0)
    ax.set_title(f"{studi}\nkontrol {sub.kontrol.iloc[0]}", fontsize=10)
    ax.tick_params(axis="x", rotation=12)
    ax.grid(alpha=.3)
axes[0].set_ylabel("state value h (symlog)")
fig.suptitle("Studi parameter Genetic Algorithm, garis merah adalah ambang feasible", fontsize=11)
fig.tight_layout()
fig.savefig(RES / "fig_ga_param.png", dpi=150)

# %%
fit = pd.read_csv(RES / "exp_ga_fitness.csv", index_col="generasi")
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(fit.index, fit["best"], lw=1.5, label="best h populasi")
ax.plot(fit.index, fit["average"], lw=1.2, ls="--", label="rata-rata h populasi")
ax.axhline(inst.reference_h, ls=":", lw=1, color="grey", label="solusi rujukan")
ax.set_yscale("symlog")
ax.set_ylim(top=0)
ax.set_xlabel("generasi")
ax.set_ylabel("state value h (symlog)")
ax.set_title("Genetic Algorithm, best dan rata-rata populasi per generasi")
ax.legend(fontsize=8)
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(RES / "fig_ga_fitness.png", dpi=150)

# %% [markdown]
# Jarak antara kurva best dan kurva rata-rata adalah ukuran keberagaman populasi.
# Jarak yang menyempit sejak generasi awal menandakan populasi sudah seragam,
# sehingga crossover antar individu yang mirip tidak menghasilkan apa-apa dan
# perbaikan hanya bisa datang dari mutasi.

# %% [markdown]
# ## 6. Kenapa Genetic Algorithm kurang stabil di persoalan ini
#
# Roulette wheel memilih parent dengan peluang sebanding fitness. Karena h selalu
# negatif, fitness digeser terhadap nilai terkecil di populasi. Masalahnya muncul
# ketika rentang fitness didominasi sebaran banyaknya pelanggaran hard constraint.

# %%
from src.local_search.genetic import selection_probabilities
from src.local_search.problem import random_state, state_values

rng = np.random.default_rng(0)
pop = np.stack([random_state(inst, rng) for _ in range(300)])
h = state_values(pop, inst)
p = selection_probabilities(h)
print(f"rentang h populasi awal      : {h.max() - h.min():,.0f}")
print(f"bobot satu pelanggaran hard  : {inst.W_hard:,.0f} "
      f"({inst.W_hard / (h.max() - h.min()) * 100:.2f}% dari rentang)")
print(f"peluang individu terbaik     : {p.max() * 100:.3f}%")
print(f"peluang bila seragam         : {100 / len(p):.3f}%")
print(f"rasio                        : {p.max() * len(p):.2f} kali")

# %% [markdown]
# Individu terbaik hanya sekitar 1,6 kali lebih mungkin terpilih dibanding
# individu sembarang. Beda satu pelanggaran hard constraint, yang justru
# menentukan feasible atau tidak, hanya sekitar setengah persen dari rentang
# fitness sehingga tenggelam. Ini kelemahan klasik fitness proportionate
# selection.
#
# Prediksi dari diagnosis ini, menaikkan laju mutasi seharusnya memperburuk
# roulette karena tidak ada gaya yang menyaring hasil eksplorasi tambahan, tetapi
# memperbaiki tournament yang hanya membandingkan peringkat. Tabel berikut
# mengujinya.

# %%
sel = pd.read_csv(RES / "exp_ga_selection.csv")
print("Banyaknya run feasible dari 5 run")
print(sel.pivot_table(index="p_mutation", columns="selection",
                      values="feasible", aggfunc="sum").to_string())
print("\nh terbaik yang dicapai")
print(sel.pivot_table(index="p_mutation", columns="selection",
                      values="h_akhir", aggfunc="max").round(2).to_string())

# %% [markdown]
# Arah pengaruhnya memang berlawanan. Menaikkan mutasi dari 0,2 ke 0,8 menjatuhkan
# roulette dari 3 run feasible menjadi 0, sedangkan tournament naik dari 2 menjadi
# 3. Hasil ini mendukung diagnosis di atas.
#
# Meski begitu roulette wheel tetap dipakai sebagai default karena itulah operator
# yang diajarkan. Tournament disediakan sebagai opsi supaya perbandingannya bisa
# ditunjukkan, bukan untuk menggantikannya.

# %% [markdown]
# ## 7. Ringkasan
#
# 1. Simulated Annealing paling sering berhasil, 8 dari 10 run, disusul Random
#    Restart dengan 7 dari 10.
# 2. Hill-Climbing dasar hampir selalu gagal, 1 dari 10, karena berhenti di local
#    maximum pertama. Kemampuan keluar dari local maximum jauh lebih menentukan
#    daripada kualitas pendakiannya.
# 3. Sideways Move hampir tidak berguna di persoalan ini karena objective
#    function-nya berbobot sehingga wilayah datar nyaris tidak ada. Hanya 1 dari 10
#    seed yang menemuinya.
# 4. Genetic Algorithm berhasil 4 dari 10 dengan variasi paling besar. Penyebabnya
#    terukur, yaitu roulette wheel kehilangan daya beda ketika rentang fitness
#    didominasi sebaran pelanggaran hard constraint.
# 5. Di antara run yang berhasil, keenam algoritma menghasilkan jadwal dengan
#    kualitas yang mirip dan semuanya mengungguli solusi rujukan.
