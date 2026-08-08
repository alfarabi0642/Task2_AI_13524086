"""Validation harness, ditulis sendiri tanpa sklearn.

Isinya sedikit tetapi harus ada lebih dulu sebelum model mana pun. Tanpa alat
ukur, setiap perubahan model jadi tebak-tebakan. Menulis sendiri juga
menghilangkan keraguan soal aturan from scratch, karena tidak ada satu pun
komponen sklearn yang menyentuh jalur menuju ``submission.csv``.

Metrik resmi kompetisi adalah macro F1, yaitu rata-rata F1 kelas 0 dan kelas 1
tanpa pembobotan.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .preprocessing import Standardizer

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
EXPERIMENT_LOG = RESULTS_DIR / "ml_experiments.csv"


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #
def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Matriks konfusi 2x2, baris = kelas sebenarnya, kolom = kelas prediksi."""
    m = np.zeros((2, 2), dtype=np.int64)
    np.add.at(m, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return m


def f1_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """F1 kelas 0 dan kelas 1. Kelas tanpa prediksi maupun kasus bernilai 0."""
    m = confusion(y_true, y_pred)
    tp = np.diag(m).astype(np.float64)
    pred_pos, real_pos = m.sum(axis=0), m.sum(axis=1)
    denom = pred_pos + real_pos
    return np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1), 0.0)


def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_per_class(y_true, y_pred).mean())


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


# --------------------------------------------------------------------------- #
# Pembagian data
# --------------------------------------------------------------------------- #
def stratified_kfold(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """k-fold dengan proporsi kelas tiap fold dijaga sama dengan keseluruhan.

    Caranya, indeks tiap kelas diacak lalu dibagikan berputar ke fold 0..k-1.
    Ukuran fold jadi selisih paling banyak satu baris per kelas.
    """
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=np.int64)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        fold_of[idx] = np.arange(len(idx)) % k
    all_idx = np.arange(len(y))
    return [(all_idx[fold_of != f], all_idx[fold_of == f]) for f in range(k)]


# --------------------------------------------------------------------------- #
# Threshold
# --------------------------------------------------------------------------- #
def best_threshold(
    y: np.ndarray, proba: np.ndarray, max_candidates: int = 400
) -> tuple[float, float]:
    """Ambang pemaksimum macro F1, dicari dari prediksi out-of-fold.

    Ambang 0,5 belum tentu optimal untuk macro F1, dan mencarinya di data
    training akan overfit. Kandidatnya adalah nilai probabilitas yang benar-benar
    muncul, disubsampel merata bila terlalu banyak. Prediksi didefinisikan
    ``proba >= threshold``.
    """
    cand = np.unique(proba)
    if len(cand) > max_candidates:
        cand = np.quantile(cand, np.linspace(0.0, 1.0, max_candidates))
    scores = [f1_macro(y, (proba >= t).astype(np.int64)) for t in cand]
    best = int(np.argmax(scores))
    return float(cand[best]), float(scores[best])


# --------------------------------------------------------------------------- #
# Cross validation
# --------------------------------------------------------------------------- #
def cross_validate(
    make_model,
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    seed: int = 42,
    standardize: bool = False,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Jalankan k-fold stratified dan kembalikan skor beserta prediksi OOF.

    ``make_model`` adalah fungsi tanpa argumen yang menghasilkan model segar
    ber-``fit(X, y)`` dan ``predict_proba(X)`` yang mengembalikan probabilitas
    kelas 1 berbentuk (n,).

    Bila ``standardize`` bernilai True, :class:`Standardizer` di-fit pada fold
    training saja lalu diterapkan ke fold validasi. Ini titik kebocoran paling
    umum, jadi penanganannya dikunci di sini dan bukan diserahkan ke pemanggil.

    ``folds`` bisa diisi untuk memakai pembagian yang persis sama dengan
    pemanggilan lain, misalnya saat membandingkan dengan sklearn.
    """
    folds = folds if folds is not None else stratified_kfold(y, k, seed)
    oof = np.zeros(len(y), dtype=np.float64)
    fit_time = 0.0

    for tr, va in folds:
        Xtr, Xva = X[tr], X[va]
        if standardize:
            st = Standardizer().fit(Xtr)
            Xtr, Xva = st.transform(Xtr), st.transform(Xva)
        model = make_model()
        t0 = time.perf_counter()
        model.fit(Xtr, y[tr])
        fit_time += time.perf_counter() - t0
        oof[va] = model.predict_proba(Xva)

    threshold, cv_tuned = best_threshold(y, oof)
    fold_scores = np.array(
        [f1_macro(y[va], (oof[va] >= threshold).astype(np.int64)) for _, va in folds]
    )
    return {
        "oof": oof,
        "threshold": threshold,
        "cv_mean": float(fold_scores.mean()),
        "cv_std": float(fold_scores.std()),
        "cv_oof": cv_tuned,
        "cv_at_half": f1_macro(y, (oof >= 0.5).astype(np.int64)),
        "fold_scores": fold_scores,
        "fit_time": fit_time / len(folds),
    }


def report(name: str, res: dict) -> str:
    """Satu baris ringkasan, dipakai di notebook maupun di terminal."""
    return (
        f"{name:<34} CV {res['cv_mean']:.5f} +- {res['cv_std']:.5f}  "
        f"thr {res['threshold']:.3f}  (thr 0,5 {res['cv_at_half']:.5f})  "
        f"fit {res['fit_time']:.2f}s"
    )


# --------------------------------------------------------------------------- #
# Catatan eksperimen
# --------------------------------------------------------------------------- #
FIELDS = ["waktu", "model", "params", "cv_mean", "cv_std", "threshold", "lb_score", "catatan"]


def log_experiment(model: str, params: str, res: dict, lb_score="", catatan="") -> None:
    """Tambahkan satu baris ke ``results/ml_experiments.csv``."""
    EXPERIMENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not EXPERIMENT_LOG.exists()
    with EXPERIMENT_LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "waktu": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "params": params,
            "cv_mean": f"{res['cv_mean']:.5f}",
            "cv_std": f"{res['cv_std']:.5f}",
            "threshold": f"{res['threshold']:.4f}",
            "lb_score": lb_score,
            "catatan": catatan,
        })


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def _selfcheck() -> None:
    y = np.array([0, 0, 1, 1])
    assert abs(f1_macro(y, np.array([0, 0, 1, 1])) - 1.0) < 1e-12
    assert abs(f1_macro(y, np.array([1, 1, 0, 0])) - 0.0) < 1e-12
    # semua diprediksi kelas mayoritas: F1 kelas 1 nol karena tp-nya nol,
    # F1 kelas 0 = 2*3/(4+3) = 6/7, jadi macro-nya 3/7
    assert abs(f1_macro(np.array([0, 0, 0, 1]), np.zeros(4, int)) - 3 / 7) < 1e-12

    # kasus asimetris yang dihitung tangan:
    # y = [0,0,0,1,1], p = [0,0,1,1,0]
    # kelas 1: tp 1, fp 1, fn 1 -> F1 = 2/(2+1+1) = 0,5
    # kelas 0: tp 2, fp 1, fn 1 -> F1 = 4/(4+1+1) = 2/3
    got = f1_macro(np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0]))
    assert abs(got - (0.5 + 2 / 3) / 2) < 1e-12, got
    print(f"  f1_macro cocok dengan hitungan tangan ({got:.6f})")

    m = confusion(np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0]))
    assert m.tolist() == [[2, 1], [1, 1]], m.tolist()

    # fold wajib disjoint, menutupi seluruh data, dan proporsional
    yy = np.array([0] * 80 + [1] * 20)
    seen = np.zeros(100, dtype=int)
    for tri, vai in stratified_kfold(yy, 5, 0):
        assert not set(tri.tolist()) & set(vai.tolist()), "train dan val bertindihan"
        assert len(tri) + len(vai) == 100
        assert abs(yy[vai].mean() - 0.2) < 0.05, "proporsi kelas fold melenceng"
        seen[vai] += 1
    assert np.all(seen == 1), "setiap baris wajib jadi validasi tepat sekali"
    print("  stratified_kfold disjoint, menutupi semua baris, proporsional")

    # seed sama menghasilkan pembagian yang sama, seed beda menghasilkan beda
    a = stratified_kfold(yy, 5, 7)[0][1]
    assert np.array_equal(a, stratified_kfold(yy, 5, 7)[0][1]), "tidak reproducible"
    assert not np.array_equal(a, stratified_kfold(yy, 5, 8)[0][1]), "seed tidak berpengaruh"

    # best_threshold wajib menemukan ambang yang jelas lebih baik daripada 0,5
    rng = np.random.default_rng(0)
    yb = (rng.random(2000) < 0.2).astype(np.int64)
    proba = np.clip(0.15 + 0.25 * yb + rng.normal(0, 0.12, 2000), 0, 1)
    thr, sc = best_threshold(yb, proba)
    assert sc >= f1_macro(yb, (proba >= 0.5).astype(np.int64)), "threshold malah memburuk"
    print(f"  best_threshold {thr:.3f} -> {sc:.4f}, ambang 0,5 -> "
          f"{f1_macro(yb, (proba >= 0.5).astype(np.int64)):.4f}")

    # cross_validate pada model boneka: OOF wajib terisi seluruhnya
    class Konstan:
        def fit(self, X, y):
            self.p = y.mean()
            return self
        def predict_proba(self, X):
            return np.full(len(X), self.p)

    res = cross_validate(Konstan, np.zeros((100, 3)), yy, k=5, seed=1)
    assert np.all(res["oof"] > 0), "ada baris OOF yang tidak pernah diprediksi"
    assert res["cv_mean"] > 0
    print("  cross_validate mengisi seluruh prediksi out-of-fold")

    print("validation.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
