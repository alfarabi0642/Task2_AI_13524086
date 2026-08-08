"""Grid search dan pemilihan model final, seluruhnya memakai harness sendiri.

Jalankan dari akar repository.

    python -m src.dtl_lr_svm.tuning

Sekitar 6 menit. Hasilnya ditulis ke ``results/ml_tuning.csv``, dan setiap
konfigurasi juga dicatat ke ``results/ml_experiments.csv``.

Simpangan baku antar fold berkisar 0,002 sampai 0,005, jadi selisih 0,001 antar
konfigurasi tidak berarti apa-apa. Tahap terakhir karenanya mengulang cross
validation pada lima seed berbeda, dan di situlah model finalnya dipilih.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .logreg import LogisticRegressionScratch
from .preprocessing import load_dataset
from .svm import LinearSVMPegasos
from .tree import DecisionTreeCART
from .validation import RESULTS_DIR, cross_validate, log_experiment, stratified_kfold

SEED = 42
SEEDS_ULANG = (42, 7, 123, 2024, 31)
FINAL_CONFIG = RESULTS_DIR / "ml_final.json"


def _catat(rows, kelompok, nama, params, res):
    rows.append({
        "kelompok": kelompok, "model": nama, "params": params,
        "cv_mean": res["cv_mean"], "cv_std": res["cv_std"],
        "threshold": res["threshold"], "fit_s": res["fit_time"],
    })
    log_experiment(nama, params, res, catatan=kelompok)
    print(f"  {params:<52} {res['cv_mean']:.5f} +- {res['cv_std']:.5f}  "
          f"thr {res['threshold']:.3f}")


def repeated_cv(buat_model, X, y, seeds=SEEDS_ULANG, standardize=False) -> dict:
    """Cross validation diulang pada beberapa pembagian fold.

    Mengembalikan rata-rata dan simpangan baku ``cv_mean`` **antar seed**. Angka
    inilah yang bisa dipakai membandingkan dua konfigurasi, karena sudah
    menyingkirkan keberuntungan satu pembagian fold tertentu.
    """
    per_seed = [
        cross_validate(buat_model, X, y, seed=s, standardize=standardize)
        for s in seeds
    ]
    m = np.array([r["cv_mean"] for r in per_seed])
    return {
        "cv_mean": float(m.mean()),
        "cv_std": float(m.std()),
        "threshold": float(np.median([r["threshold"] for r in per_seed])),
        "fit_time": float(np.mean([r["fit_time"] for r in per_seed])),
        "per_seed": m,
        "thresholds": np.array([r["threshold"] for r in per_seed]),
    }


def _params_text(kw: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in kw.items())


def main() -> None:
    X, y, X_test, id_test, names, sample = load_dataset()
    folds = stratified_kfold(y, k=5, seed=SEED)
    rows: list[dict] = []
    print(f"data {X.shape}, 5-fold stratified seed {SEED}\n")

    # ---------------------------------------------------------------- tahap 1
    # min_samples_leaf adalah pengendali overfitting yang sebenarnya di sini,
    # jadi disisir lebih rapat daripada yang lain
    print("Tahap 1, min_samples_leaf pada max_depth=None")
    for leaf in (10, 20, 30, 40, 50, 60, 80, 100, 150, 200):
        res = cross_validate(
            lambda l=leaf: DecisionTreeCART(max_depth=None, min_samples_leaf=l),
            X, y, folds=folds,
        )
        _catat(rows, "tahap1_leaf", "CART", f"max_depth=None, min_samples_leaf={leaf}", res)

    t1 = pd.DataFrame([r for r in rows if r["kelompok"] == "tahap1_leaf"])
    LEAF = int(t1.sort_values(["cv_mean", "cv_std"], ascending=[False, True])
               .iloc[0]["params"].split("=")[-1])
    print(f"  -> min_samples_leaf terbaik {LEAF}\n")

    # ---------------------------------------------------------------- tahap 2
    # binning satu-satunya aproksimasi pada CART ini, harganya diukur
    print("Tahap 2, max_bins")
    for bins in (8, 16, 32, 64, 128, 255):
        res = cross_validate(
            lambda b=bins: DecisionTreeCART(max_depth=None, min_samples_leaf=LEAF, max_bins=b),
            X, y, folds=folds,
        )
        _catat(rows, "tahap2_bins", "CART", f"min_samples_leaf={LEAF}, max_bins={bins}", res)

    t2 = pd.DataFrame([r for r in rows if r["kelompok"] == "tahap2_bins"])
    BINS = int(t2.sort_values(["cv_mean", "cv_std"], ascending=[False, True])
               .iloc[0]["params"].split("=")[-1])
    print(f"  -> max_bins terbaik {BINS}\n")

    # ---------------------------------------------------------------- tahap 3
    print("Tahap 3, min_impurity_decrease")
    for mid in (0.0, 1e-6, 1e-5, 1e-4, 1e-3):
        res = cross_validate(
            lambda m=mid: DecisionTreeCART(
                max_depth=None, min_samples_leaf=LEAF, max_bins=BINS,
                min_impurity_decrease=m),
            X, y, folds=folds,
        )
        _catat(rows, "tahap3_mid", "CART",
               f"min_samples_leaf={LEAF}, max_bins={BINS}, min_impurity_decrease={mid:g}", res)

    t3 = pd.DataFrame([r for r in rows if r["kelompok"] == "tahap3_mid"])
    MID = float(t3.sort_values(["cv_mean", "cv_std"], ascending=[False, True])
                .iloc[0]["params"].split("=")[-1])
    print(f"  -> min_impurity_decrease terbaik {MID:g}\n")

    # ---------------------------------------------------------------- tahap 4
    print(f"Tahap 4, kandidat teratas diulang pada {len(SEEDS_ULANG)} pembagian fold")
    kandidat = {
        f"leaf={LEAF}, bins={BINS}, mid={MID:g}": dict(
            min_samples_leaf=LEAF, max_bins=BINS, min_impurity_decrease=MID),
        "leaf=40, bins=64": dict(min_samples_leaf=40),
        "leaf=50, bins=64 (dasar)": dict(min_samples_leaf=50),
        "leaf=60, bins=64": dict(min_samples_leaf=60),
        "leaf=50, bins=128": dict(min_samples_leaf=50, max_bins=128),
        "depth=6, leaf=50": dict(max_depth=6, min_samples_leaf=50),
        "depth=8, leaf=50": dict(max_depth=8, min_samples_leaf=50),
        "depth=10, leaf=50": dict(max_depth=10, min_samples_leaf=50),
        "depth=12, leaf=50": dict(max_depth=12, min_samples_leaf=50),
    }
    ulang = []
    for nama, kw in kandidat.items():
        kw = {"max_depth": None, **kw}
        r = repeated_cv(lambda kw=kw: DecisionTreeCART(**kw), X, y)
        params = _params_text(kw)
        ulang.append({"kandidat": nama, **{k: r[k] for k in ("cv_mean", "cv_std", "threshold")},
                      "terburuk": float(r["per_seed"].min()),
                      "terbaik": float(r["per_seed"].max()),
                      "per_seed": r["per_seed"].tolist(), "kw": kw})
        rows.append({
            "kelompok": "tahap4_repeated", "model": "CART",
            "params": params, "cv_mean": r["cv_mean"], "cv_std": r["cv_std"],
            "threshold": r["threshold"], "fit_s": r["fit_time"],
        })
        log_experiment("CART repeated 5x5", params, r, catatan="tahap4_repeated")
        print(f"  {nama:<40} {r['cv_mean']:.5f} +- {r['cv_std']:.5f} "
              f"antar seed  [{r['per_seed'].min():.5f}, {r['per_seed'].max():.5f}]")

    ulang = pd.DataFrame(ulang).sort_values(["cv_mean", "cv_std"], ascending=[False, True])
    FINAL = ulang.iloc[0]
    print(f"\n  -> kandidat final: {FINAL.kandidat}")
    print(f"     {FINAL['kw']}")

    # ---------------------------------------------------------------- tahap 5
    # kedua model linear tidak akan menang, tetapi titik terbaiknya tetap dicari
    print("\nTahap 5, titik terbaik model linear")
    lr_kw = dict(lr=0.5, n_iter=2000, class_weight="balanced", tol=0)
    res_lr = cross_validate(lambda: LogisticRegressionScratch(**lr_kw), X, y,
                            folds=folds, standardize=True)
    _catat(rows, "tahap5_linear", "LogReg", "lr=0.5, n_iter=2000, class_weight=balanced", res_lr)

    svm_kw = dict(lambda_=1e-3, epochs=20)
    res_svm = cross_validate(lambda: LinearSVMPegasos(**svm_kw), X, y,
                             folds=folds, standardize=True)
    _catat(rows, "tahap5_linear", "SVM", "lambda=0.001, epochs=20", res_svm)

    # ---------------------------------------------------------------- simpan
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "ml_tuning.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    spec = {
        "schema_version": 1,
        "model": "tree",
        "params": FINAL["kw"],
        "threshold": float(FINAL["threshold"]),
        "selection": {
            "method": "5x5 repeated stratified cross validation",
            "seeds": list(SEEDS_ULANG),
            "cv_mean": float(FINAL["cv_mean"]),
            "cv_std_between_seeds": float(FINAL["cv_std"]),
            "cv_min": float(FINAL["terburuk"]),
            "cv_max": float(FINAL["terbaik"]),
            "cv_mean_per_seed": FINAL["per_seed"],
        },
    }
    FINAL_CONFIG.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"\nseluruh {len(rows)} konfigurasi ditulis ke {out.name} dan ml_experiments.csv")
    print(f"spesifikasi model final ditulis ke {FINAL_CONFIG.name}")

    print("\nModel final untuk submission")
    print(f"  DecisionTreeCART({_params_text(FINAL['kw'])})")
    print(f"  macro F1 {FINAL.cv_mean:.5f} +- {FINAL.cv_std:.5f} atas "
          f"{len(SEEDS_ULANG)} pembagian fold")
    print("  hasilkan submission dengan: python -m src.dtl_lr_svm.submit --model tree")


if __name__ == "__main__":
    main()
