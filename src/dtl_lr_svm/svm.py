"""Support Vector Machine linear, solver Pegasos, ditulis dari nol dengan numpy.

Persoalan primal yang diselesaikan.

    minimalkan  (lambda/2)||w||^2 + (1/n) jumlah maks(0, 1 - y_i (w.x_i + b))
    dengan y dalam {-1, +1}

Varian yang dipakai mini-batch Pegasos, ukuran batch ``k``.

    eta_t = 1 / (lambda t)
    A+    = { i dalam batch : y_i (w.x_i + b) < 1 }
    w     <- (1 - eta_t lambda) w + (eta_t / k) jumlah_{A+} y_i x_i
    b     <- b + (eta_t / k) jumlah_{A+} y_i
    w     <- min(1, (1/sqrt(lambda)) / ||w||) w        (langkah proyeksi)

Label wajib -1 dan +1, dikonversi di ``fit`` dan diperiksa di self-check. Fitur
wajib distandardisasi. Skor margin bukan probabilitas, jadi dikalibrasi dengan
Platt scaling memakai Logistic Regression sendiri. Hubungan dengan sklearn,
``C`` kira-kira ``1 / (lambda n)``.
"""

from __future__ import annotations

import numpy as np

from .logreg import LogisticRegressionScratch


class LinearSVMPegasos:
    """SVM linear soft-margin, dilatih dengan mini-batch Pegasos.

    Parameter
    ---------
    lambda_
        Kekuatan regularisasi. Makin kecil makin longgar marginnya. Setara
        dengan ``C = 1 / (lambda_ * n)`` pada ``LinearSVC``.
    epochs
        Banyaknya lintasan atas data. Jumlah langkah = ``epochs * n / batch_size``.
    batch_size
        Ukuran mini-batch.
    calibrate
        Pasang Platt scaling supaya ``predict_proba`` tersedia.
    """

    def __init__(
        self,
        lambda_: float = 1e-4,
        epochs: int = 10,
        batch_size: int = 64,
        calibrate: bool = True,
        random_state: int = 42,
    ):
        self.lambda_ = lambda_
        self.epochs = epochs
        self.batch_size = batch_size
        self.calibrate = calibrate
        self.random_state = random_state

    def objective(self, X: np.ndarray, s: np.ndarray) -> float:
        """Nilai fungsi tujuan primal, ``s`` adalah label dalam {-1, +1}."""
        margin = np.maximum(0.0, 1.0 - s * (X @ self.w + self.b))
        return float(0.5 * self.lambda_ * self.w @ self.w + margin.mean())

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVMPegasos":
        X = np.asarray(X, dtype=np.float64)
        # konversi label ke -1 dan +1
        s = np.where(np.asarray(y) == 1, 1.0, -1.0)

        n, d = X.shape
        k = min(self.batch_size, n)
        rng = np.random.default_rng(self.random_state)
        self.w = np.zeros(d)
        self.b = 0.0
        radius = 1.0 / np.sqrt(self.lambda_)
        self.objective_history_ = []

        t = 0
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n - k + 1, k):
                t += 1
                idx = order[start : start + k]
                Xi, si = X[idx], s[idx]
                eta = 1.0 / (self.lambda_ * t)

                viol = si * (Xi @ self.w + self.b) < 1.0
                self.w *= 1.0 - eta * self.lambda_
                if viol.any():
                    self.w += (eta / k) * (si[viol] @ Xi[viol])
                    self.b += (eta / k) * si[viol].sum()

                # langkah proyeksi dari makalah aslinya. Tanpa ini, lambda kecil
                # membuat eta pada langkah-langkah awal sangat besar dan ||w||
                # meledak sebelum sempat mengecil lagi.
                norm = np.linalg.norm(self.w)
                if norm > radius:
                    self.w *= radius / norm

            self.objective_history_.append(self.objective(X, s))

        self.n_steps_ = t
        if self.calibrate:
            self._fit_platt(X, np.asarray(y, dtype=np.float64))
        return self

    def _fit_platt(self, X: np.ndarray, y: np.ndarray) -> None:
        """Platt scaling, regresi logistik satu fitur di atas skor margin.

        Di-fit pada skor data training. Kalibrasinya jadi sedikit terlalu
        percaya diri, tetapi transformasinya monoton naik sehingga urutan
        peringkat sampel tidak berubah sama sekali. Karena macro F1 dihitung
        setelah threshold disetel pada prediksi out-of-fold, skor akhirnya tidak
        terpengaruh. Gunanya semata agar threshold bisa dibaca sebagai
        probabilitas dan API-nya seragam dengan dua model lain.
        """
        z = self.decision_function(X).reshape(-1, 1)
        self.platt_ = LogisticRegressionScratch(lr=0.5, n_iter=500, tol=1e-10).fit(z, y)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.calibrate:
            raise RuntimeError("predict_proba butuh calibrate=True")
        return self.platt_.predict_proba(self.decision_function(X).reshape(-1, 1))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        if self.calibrate:
            return (self.predict_proba(X) >= threshold).astype(np.int64)
        return (self.decision_function(X) >= 0.0).astype(np.int64)

    def equivalent_C(self, n: int) -> float:
        """``C`` pada LinearSVC yang kira-kira setara dengan ``lambda_`` ini."""
        return 1.0 / (self.lambda_ * n)


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def _selfcheck() -> None:
    rng = np.random.default_rng(0)

    # data terpisah linear dengan margin lebar
    X = rng.normal(size=(600, 3))
    w_true = np.array([1.5, -1.0, 0.0])
    y = (X @ w_true + 0.3 > 0).astype(np.int64)

    m = LinearSVMPegasos(lambda_=1e-3, epochs=20).fit(X, y)

    # 1. bug nomor satu, model yang lupa mengubah label ke -1 dan +1 akan
    #    memprediksi satu kelas saja pada data seimbang seperti ini
    pred = m.predict(X)
    assert set(np.unique(pred).tolist()) == {0, 1}, "model cuma memprediksi satu kelas"
    acc = (pred == y).mean()
    assert acc > 0.97, acc
    print(f"  data terpisah linear: akurasi {acc:.4f}, kedua kelas diprediksi")

    # 2. arah hyperplane wajib cocok dengan bobot yang membangkitkan data
    assert np.corrcoef(m.w, w_true)[0, 1] > 0.99, m.w

    # 3. fungsi tujuan wajib menurun sepanjang epoch
    h = m.objective_history_
    assert h[-1] < h[0], h
    assert h[-1] < 0.5 * h[0], "konvergensinya terlalu lambat"
    print(f"  objective {h[0]:.4f} -> {h[-1]:.4f} dalam {m.n_steps_} langkah")

    # 4. lambda besar wajib menghasilkan ||w|| kecil, dan wajib di dalam bola
    #    proyeksi 1/sqrt(lambda)
    for lam in (1e-4, 1e-2, 1.0):
        mm = LinearSVMPegasos(lambda_=lam, epochs=10, calibrate=False).fit(X, y)
        assert np.linalg.norm(mm.w) <= 1.0 / np.sqrt(lam) + 1e-9, lam
        print(f"    lambda={lam:<6g} ||w||={np.linalg.norm(mm.w):8.4f}  "
              f"C setara {mm.equivalent_C(len(X)):.4g}")
    lo = LinearSVMPegasos(lambda_=1e-4, epochs=10, calibrate=False).fit(X, y)
    hi = LinearSVMPegasos(lambda_=1.0, epochs=10, calibrate=False).fit(X, y)
    assert np.linalg.norm(hi.w) < np.linalg.norm(lo.w), "regularisasi tidak berpengaruh"

    # 5. Platt scaling wajib monoton naik terhadap skor margin, sebab kalau tidak
    #    kalibrasinya akan mengubah peringkat sampel dan merusak threshold tuning
    Xs = rng.normal(size=(200, 3))
    d, p = m.decision_function(Xs), m.predict_proba(Xs)
    o = np.argsort(d)
    assert np.all(np.diff(p[o]) >= -1e-12), "Platt scaling tidak monoton"
    assert p.min() >= 0.0 and p.max() <= 1.0
    # sampel dengan probabilitas berbeda wajib tetap berurutan sama seperti skor
    # margin-nya. Kesetaraan penuh tidak diuji karena sigmoid jenuh persis di 0
    # dan 1 untuk skor ekstrem, sehingga muncul nilai kembar. Sampel kembar itu
    # semuanya di ujung yang sudah pasti, jadi tidak mempengaruhi threshold.
    beda = np.diff(p[o]) > 0
    assert np.all(np.diff(d[o])[beda] > 0), "urutan Platt tidak cocok dengan margin"
    print(f"  Platt scaling monoton, {int((~beda).sum())} dari {len(o) - 1} pasangan "
          f"kembar akibat sigmoid jenuh di ujung")

    # 6. hasil wajib reproducible pada seed yang sama
    a = LinearSVMPegasos(random_state=7, epochs=5).fit(X, y)
    b = LinearSVMPegasos(random_state=7, epochs=5).fit(X, y)
    assert np.allclose(a.w, b.w) and a.b == b.b, "tidak reproducible"

    # 7. kasus tidak seimbang, model tidak boleh runtuh ke kelas mayoritas
    yi = (rng.random(2000) < 0.15).astype(np.int64)
    Xi = rng.normal(size=(2000, 2)) + yi[:, None] * 1.5
    mi = LinearSVMPegasos(lambda_=1e-3, epochs=20).fit(Xi, yi)
    assert mi.predict(Xi).sum() > 0, "runtuh ke kelas mayoritas"
    print(f"  kelas 15%: {mi.predict(Xi).sum()} prediksi positif dari {yi.sum()} kasus")

    print("svm.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
