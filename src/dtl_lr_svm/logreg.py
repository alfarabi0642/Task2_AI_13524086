"""Logistic Regression, ditulis dari nol dengan numpy.

    z    = Xw + b
    p    = sigma(z) = 1 / (1 + e^-z)
    Loss = (1/n) jumlah s_i [ log(1 + e^z_i) - y_i z_i ] + (lambda/2) ||w||^2
    dL/dw = (1/n) X^T [ s * (p - y) ] + lambda w
    dL/db = (1/n) jumlah s * (p - y)

``s_i`` bobot sampel dari class weight ``s_c = n / (2 n_c)``, rata-ratanya tepat
1. Bias tidak diregularisasi. Loss ditulis sebagai ``logaddexp(0, z) - y z``
supaya tetap berhingga untuk ``z`` besar. Fitur wajib distandardisasi, dan itu
ditangani ``cross_validate``, bukan di sini. Optimizer ``gd`` atau ``adam``.
"""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid yang tidak meluap untuk ``z`` bertanda apa pun."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


class LogisticRegressionScratch:
    """Regresi logistik biner dengan regularisasi L2.

    Parameter
    ---------
    lr
        Learning rate.
    n_iter
        Banyaknya iterasi full-batch.
    lambda_
        Kekuatan regularisasi L2 pada ``w``.
    class_weight
        ``None`` atau ``"balanced"``.
    optimizer
        ``"gd"`` atau ``"adam"``.
    tol
        Berhenti bila perbaikan loss di bawah ini. ``0`` berarti jalan sampai
        ``n_iter``.
    trace
        Bila dinyalakan, ``fit`` menyimpan ``(w, b)`` setiap iterasi ke
        ``param_history_``.
    """

    def __init__(
        self,
        lr: float = 0.1,
        n_iter: int = 2000,
        lambda_: float = 0.0,
        class_weight: str | None = None,
        optimizer: str = "gd",
        tol: float = 1e-9,
        random_state: int = 42,
        trace: bool = False,
    ):
        self.lr = lr
        self.n_iter = n_iter
        self.lambda_ = lambda_
        self.class_weight = class_weight
        self.optimizer = optimizer
        self.tol = tol
        self.random_state = random_state
        self.trace = trace

    # -- bagian yang diuji gradient check ----------------------------------- #
    def _sample_weight(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones(len(y))
        n = len(y)
        cnt = np.bincount(y.astype(np.int64), minlength=2).astype(np.float64)
        cnt[cnt == 0] = 1.0
        return (n / (2.0 * cnt))[y.astype(np.int64)]

    def _loss(self, X, y, w, b) -> float:
        z = X @ w + b
        data = np.mean(self._sw * (np.logaddexp(0.0, z) - y * z))
        return float(data + 0.5 * self.lambda_ * w @ w)

    def _gradient(self, X, y, w, b):
        r = self._sw * (sigmoid(X @ w + b) - y)
        return X.T @ r / len(y) + self.lambda_ * w, float(r.mean())

    # -- fit ---------------------------------------------------------------- #
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionScratch":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self._sw = self._sample_weight(y)
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.loss_history_ = []
        self.param_history_ = []

        m_w = v_w = np.zeros_like(self.w)
        m_b = v_b = 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        prev = np.inf

        for t in range(1, self.n_iter + 1):
            gw, gb = self._gradient(X, y, self.w, self.b)
            if self.optimizer == "adam":
                m_w, v_w = b1 * m_w + (1 - b1) * gw, b2 * v_w + (1 - b2) * gw**2
                m_b, v_b = b1 * m_b + (1 - b1) * gb, b2 * v_b + (1 - b2) * gb**2
                mh_w, vh_w = m_w / (1 - b1**t), v_w / (1 - b2**t)
                mh_b, vh_b = m_b / (1 - b1**t), v_b / (1 - b2**t)
                self.w -= self.lr * mh_w / (np.sqrt(vh_w) + eps)
                self.b -= self.lr * mh_b / (np.sqrt(vh_b) + eps)
            else:
                self.w -= self.lr * gw
                self.b -= self.lr * gb

            loss = self._loss(X, y, self.w, self.b)
            self.loss_history_.append(loss)
            if self.trace:
                self.param_history_.append((self.w.copy(), self.b))
            if self.tol > 0 and abs(prev - loss) < self.tol:
                break
            prev = loss

        self.n_iter_ = len(self.loss_history_)
        return self

    # -- prediksi ----------------------------------------------------------- #
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64) @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def coef_table(self, names: list[str]) -> list[tuple[str, float]]:
        """Koefisien diurutkan dari yang pengaruhnya terbesar."""
        return sorted(zip(names, self.w), key=lambda kv: -abs(kv[1]))


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def _grad_check() -> None:
    """Gradien analitik lawan selisih hingga terpusat."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = (rng.random(30) > 0.5).astype(np.float64)

    for cw in (None, "balanced"):
        m = LogisticRegressionScratch(lambda_=0.01, class_weight=cw)
        m._sw = m._sample_weight(y)
        w = rng.normal(size=4)
        b = 0.3
        gw, gb = m._gradient(X, y, w, b)
        eps = 1e-6
        for j in range(4):
            wp, wm = w.copy(), w.copy()
            wp[j] += eps
            wm[j] -= eps
            num = (m._loss(X, y, wp, b) - m._loss(X, y, wm, b)) / (2 * eps)
            assert abs(num - gw[j]) < 1e-7, (cw, j, num, gw[j])
        num_b = (m._loss(X, y, w, b + eps) - m._loss(X, y, w, b - eps)) / (2 * eps)
        assert abs(num_b - gb) < 1e-7, (cw, num_b, gb)
    print("  gradient check OK (w dan b, dengan dan tanpa class weight)")


def _selfcheck() -> None:
    rng = np.random.default_rng(1)
    _grad_check()

    # sigmoid wajib tidak meluap dan tetap tepat di ekor
    z = np.array([-800.0, -50.0, 0.0, 50.0, 800.0])
    p = sigmoid(z)
    assert np.isfinite(p).all() and p[0] == 0.0 and p[-1] == 1.0 and p[2] == 0.5
    # loss wajib berhingga pada z ekstrem
    m = LogisticRegressionScratch()
    m._sw = np.ones(5)
    assert np.isfinite(m._loss(np.eye(5) * 800.0, np.ones(5), np.ones(5), 0.0))
    print("  sigmoid dan loss tetap berhingga pada |z| = 800")

    # data terpisah linear, loss wajib turun monoton dan pemisahannya sempurna
    X = rng.normal(size=(400, 3))
    y = (X @ np.array([2.0, -1.0, 0.5]) + 0.4 > 0).astype(np.int64)
    m = LogisticRegressionScratch(lr=0.5, n_iter=3000, tol=0).fit(X, y)
    d = np.diff(m.loss_history_)
    assert (d <= 1e-12).all(), f"loss naik di {int(np.argmax(d))}, learning rate kebesaran"
    assert (m.predict(X) == y).mean() > 0.99, (m.predict(X) == y).mean()
    print(f"  loss turun monoton {m.loss_history_[0]:.4f} -> {m.loss_history_[-1]:.4f}, "
          f"akurasi {(m.predict(X) == y).mean():.4f}")

    # arah koefisien wajib cocok dengan bobot yang membangkitkan data
    assert np.corrcoef(m.w, [2.0, -1.0, 0.5])[0, 1] > 0.98, m.w

    # trace wajib mencatat setiap iterasi dan berakhir tepat di parameter final
    tr = LogisticRegressionScratch(lr=0.5, n_iter=50, tol=0, trace=True).fit(X, y)
    assert len(tr.param_history_) == tr.n_iter_ == 50, len(tr.param_history_)
    assert np.array_equal(tr.param_history_[-1][0], tr.w) and tr.param_history_[-1][1] == tr.b
    assert not LogisticRegressionScratch(n_iter=5, tol=0).fit(X, y).param_history_
    print(f"  trace mencatat {len(tr.param_history_)} langkah, mati secara bawaan")

    # regularisasi wajib menyusutkan koefisien
    big = LogisticRegressionScratch(lr=0.5, n_iter=1500, lambda_=0.0, tol=0).fit(X, y)
    small = LogisticRegressionScratch(lr=0.5, n_iter=1500, lambda_=1.0, tol=0).fit(X, y)
    assert np.abs(small.w).sum() < np.abs(big.w).sum()
    print(f"  L2 menyusutkan ||w||_1 dari {np.abs(big.w).sum():.2f} ke "
          f"{np.abs(small.w).sum():.2f}")

    # class weight wajib menaikkan recall kelas minoritas
    yi = (rng.random(2000) < 0.1).astype(np.int64)
    Xi = rng.normal(size=(2000, 2)) + yi[:, None] * 0.8
    plain = LogisticRegressionScratch(lr=0.3, n_iter=800, tol=0).fit(Xi, yi)
    bal = LogisticRegressionScratch(lr=0.3, n_iter=800, class_weight="balanced", tol=0).fit(Xi, yi)
    rec = lambda mm: (mm.predict(Xi)[yi == 1]).mean()
    assert rec(bal) > rec(plain), (rec(plain), rec(bal))
    print(f"  class weight menaikkan recall kelas 1 dari {rec(plain):.3f} ke {rec(bal):.3f}")

    # Adam wajib mencapai loss yang tidak lebih buruk daripada GD
    gd = LogisticRegressionScratch(lr=0.1, n_iter=300, tol=0).fit(X, y)
    ad = LogisticRegressionScratch(lr=0.1, n_iter=300, optimizer="adam", tol=0).fit(X, y)
    print(f"  300 iterasi: GD loss {gd.loss_history_[-1]:.5f}, Adam {ad.loss_history_[-1]:.5f}")
    assert ad.loss_history_[-1] <= gd.loss_history_[-1] + 1e-9

    print("logreg.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
