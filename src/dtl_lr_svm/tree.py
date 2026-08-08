"""Decision Tree Learning, varian CART, ditulis dari nol dengan numpy.

    Gini(S)          = 1 - jumlah p_k^2
    WeightedGini     = (|S_L|/|S|) Gini(S_L) + (|S_R|/|S|) Gini(S_R)
    ImpurityDecrease = Gini(S) - WeightedGini

Dua hal yang membuatnya layak dijalankan di 28.800 baris. Setiap fitur di-pre-bin
ke paling banyak ``max_bins`` quantile bin sekali di awal, sehingga kandidat
threshold-nya tinggal ``max_bins - 1``. Gini seluruh kandidat sebuah fitur lalu
dihitung sekaligus lewat ``bincount`` dan ``cumsum``, tanpa loop Python, jadi
biaya per node O(d * (n_node + max_bins)).
"""

from __future__ import annotations

import numpy as np


class DecisionTreeCART:
    """Pohon keputusan biner, kriteria Gini, khusus klasifikasi dua kelas.

    Parameter
    ---------
    max_depth
        Kedalaman maksimum. ``None`` berarti tumbuh sampai murni.
    min_samples_split
        Node dengan sampel kurang dari ini tidak dipecah lagi.
    min_samples_leaf
        Split ditolak bila salah satu sisinya lebih kecil dari ini. Ini
        pengendali overfitting yang paling berpengaruh di dataset ini.
    min_impurity_decrease
        Split ditolak bila penurunan Gini-nya di bawah ini.
    max_bins
        Banyaknya quantile bin per fitur.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_bins: int = 64,
        random_state: int = 42,
    ):
        self.max_depth = max_depth
        self.min_samples_split = max(2, min_samples_split)
        self.min_samples_leaf = max(1, min_samples_leaf)
        self.min_impurity_decrease = min_impurity_decrease
        self.max_bins = max_bins
        self.random_state = random_state

    # -- binning ------------------------------------------------------------ #
    def _fit_bins(self, X: np.ndarray) -> None:
        """Turunkan tepi bin per fitur dari data training.

        Tepi ke-``b`` adalah threshold kandidat ke-``b``. Dengan
        ``searchsorted`` sisi kiri, "kode bin <= b" persis sama artinya dengan
        "x <= edges[b]", sehingga pohon bisa disimpan dalam threshold nilai asli
        dan prediksi tidak perlu membin ulang.
        """
        q = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        self.bin_edges_ = [np.unique(np.quantile(X[:, j], q)) for j in range(X.shape[1])]

    def _bin(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(self.bin_edges_)]
        ).astype(np.int32)

    # -- pencarian split ---------------------------------------------------- #
    def _best_split(self, Xb: np.ndarray, y: np.ndarray, idx: np.ndarray):
        """(gain, fitur, bin) terbaik pada node ``idx``, atau gain 0 bila tidak ada.

        Untuk sebuah fitur, ``cnt`` dan ``pos`` adalah histogram jumlah sampel
        dan jumlah kelas positif per bin. Kumulatifnya langsung memberi statistik
        anak kiri untuk SELURUH kandidat threshold sekaligus.
        """
        n = len(idx)
        yi = y[idx]
        n_pos = float(yi.sum())
        best_gain, best_j, best_b = 0.0, -1, -1
        msl = self.min_samples_leaf

        for j, edges in enumerate(self.bin_edges_):
            if len(edges) == 0:
                continue  # fitur konstan, tidak ada threshold yang mungkin
            col = Xb[idx, j]
            nbin = len(edges) + 1
            cnt = np.bincount(col, minlength=nbin).astype(np.float64)
            pos = np.bincount(col, weights=yi, minlength=nbin)

            nl = np.cumsum(cnt)[:-1]
            pl = np.cumsum(pos)[:-1]
            nr = n - nl
            pr = n_pos - pl

            valid = (nl >= msl) & (nr >= msl)
            if not valid.any():
                continue
            # penyebut dijaga agar tidak nol pada kandidat yang tidak valid;
            # nilainya tidak dipakai karena disingkirkan oleh mask di bawah
            dl = np.where(nl > 0, nl, 1.0)
            dr = np.where(nr > 0, nr, 1.0)
            child = pl * (nl - pl) / dl + pr * (nr - pr) / dr
            gain = (2.0 / n) * (n_pos * (n - n_pos) / n - child)
            gain = np.where(valid, gain, -np.inf)

            b = int(np.argmax(gain))
            if gain[b] > best_gain:
                best_gain, best_j, best_b = float(gain[b]), j, b

        return best_gain, best_j, best_b

    # -- pembangunan -------------------------------------------------------- #
    def _new_node(self, n: int, n_pos: int) -> int:
        self.feature_.append(-1)
        self.threshold_.append(np.nan)
        self.left_.append(-1)
        self.right_.append(-1)
        self.value_.append(n_pos / n)
        self.n_samples_.append(n)
        self.gain_.append(0.0)
        return len(self.feature_) - 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeCART":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.n_features_ = X.shape[1]
        self._fit_bins(X)
        Xb = self._bin(X)

        self.feature_, self.threshold_ = [], []
        self.left_, self.right_ = [], []
        self.value_, self.n_samples_, self.gain_ = [], [], []

        idx0 = np.arange(len(y))
        root = self._new_node(len(y), int(y.sum()))
        # stack eksplisit, bukan rekursi, karena pohon tanpa batas kedalaman bisa
        # melewati batas rekursi Python tanpa peringatan yang berguna
        stack = [(root, idx0, 0)]
        while stack:
            node, idx, depth = stack.pop()
            n = len(idx)
            n_pos = self.value_[node] * n
            if (
                (self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split
                or n_pos == 0
                or n_pos == n
            ):
                continue

            gain, j, b = self._best_split(Xb, y, idx)
            if j < 0 or gain <= 0.0 or gain < self.min_impurity_decrease:
                continue

            mask = Xb[idx, j] <= b
            li, ri = idx[mask], idx[~mask]
            self.feature_[node] = j
            self.threshold_[node] = float(self.bin_edges_[j][b])
            self.gain_[node] = gain
            self.left_[node] = self._new_node(len(li), int(y[li].sum()))
            self.right_[node] = self._new_node(len(ri), int(y[ri].sum()))
            stack.append((self.left_[node], li, depth + 1))
            stack.append((self.right_[node], ri, depth + 1))

        for name in ("feature_", "left_", "right_", "n_samples_"):
            setattr(self, name, np.array(getattr(self, name), dtype=np.int64))
        for name in ("threshold_", "value_", "gain_"):
            setattr(self, name, np.array(getattr(self, name), dtype=np.float64))
        return self

    # -- prediksi ----------------------------------------------------------- #
    def apply(self, X: np.ndarray) -> np.ndarray:
        """Indeks daun yang dicapai setiap baris."""
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X), dtype=np.int64)
        stack = [(0, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if self.feature_[node] < 0 or len(idx) == 0:
                out[idx] = node
                continue
            m = X[idx, self.feature_[node]] <= self.threshold_[node]
            stack.append((self.left_[node], idx[m]))
            stack.append((self.right_[node], idx[~m]))
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Proporsi kelas 1 di daun tempat setiap baris mendarat."""
        return self.value_[self.apply(X)]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    # -- introspeksi -------------------------------------------------------- #
    @property
    def n_nodes(self) -> int:
        return len(self.feature_)

    @property
    def n_leaves(self) -> int:
        return int((self.feature_ < 0).sum())

    @property
    def depth(self) -> int:
        d, stack = 0, [(0, 0)]
        while stack:
            node, dep = stack.pop()
            d = max(d, dep)
            if self.feature_[node] >= 0:
                stack.append((self.left_[node], dep + 1))
                stack.append((self.right_[node], dep + 1))
        return d

    @property
    def feature_importances_(self) -> np.ndarray:
        """Total penurunan Gini per fitur, dibobot banyaknya sampel, dinormalkan."""
        imp = np.zeros(self.n_features_)
        internal = np.flatnonzero(self.feature_ >= 0)
        np.add.at(
            imp,
            self.feature_[internal],
            self.gain_[internal] * self.n_samples_[internal],
        )
        return imp / imp.sum() if imp.sum() > 0 else imp

    def export_text(self, names: list[str] | None = None, max_depth: int | None = None) -> str:
        """Pohon dalam bentuk teks. ``max_depth`` memotong tampilan, bukan pohonnya."""
        names = names or [f"x[{i}]" for i in range(self.n_features_)]
        lines: list[str] = []

        def walk(node: int, depth: int, prefix: str) -> None:
            pad = "  " * depth
            n, v = self.n_samples_[node], self.value_[node]
            if self.feature_[node] < 0:
                lines.append(f"{pad}{prefix}daun: p(1)={v:.3f}, n={n}")
                return
            if max_depth is not None and depth >= max_depth:
                lines.append(f"{pad}{prefix}... (dipotong) p(1)={v:.3f}, n={n}")
                return
            f, t = names[self.feature_[node]], self.threshold_[node]
            lines.append(f"{pad}{prefix}{f} <= {t:.4g}  (n={n}, p(1)={v:.3f})")
            walk(self.left_[node], depth + 1, "ya  -> ")
            walk(self.right_[node], depth + 1, "tdk -> ")

        walk(0, 0, "")
        return "\n".join(lines)

    def export_dot(self, names: list[str] | None = None, max_depth: int | None = None) -> str:
        """Sumber Graphviz. ``dot -Tpng pohon.dot -o pohon.png``."""
        names = names or [f"x[{i}]" for i in range(self.n_features_)]
        out = ["digraph Tree {", '  node [shape=box, style="filled", fontname="Helvetica"];']

        def color(v: float) -> str:
            # biru untuk mayoritas kelas 0, jingga untuk mayoritas kelas 1
            a = int(40 + 160 * abs(2 * v - 1))
            return f"#4c78a8{255 - a:02x}" if v < 0.5 else f"#f58518{255 - a:02x}"

        def walk(node: int, depth: int) -> None:
            v, n = self.value_[node], self.n_samples_[node]
            leaf = self.feature_[node] < 0 or (max_depth is not None and depth >= max_depth)
            label = (
                f"p(1) = {v:.3f}\\nn = {n}"
                if leaf
                else f"{names[self.feature_[node]]}\\n<= {self.threshold_[node]:.4g}"
                     f"\\ngini turun {self.gain_[node]:.4f}\\nn = {n}\\np(1) = {v:.3f}"
            )
            out.append(f'  {node} [label="{label}", fillcolor="{color(v)}"];')
            if leaf:
                return
            for child, tag in ((self.left_[node], "ya"), (self.right_[node], "tidak")):
                out.append(f'  {node} -> {child} [label="{tag}"];')
                walk(child, depth + 1)

        walk(0, 0)
        out.append("}")
        return "\n".join(out)


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def _gini_brute(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 1.0 - p**2 - (1 - p) ** 2


def _selfcheck() -> None:
    rng = np.random.default_rng(0)

    # 1. pencarian split tervektorisasi wajib sama dengan enumerasi naif
    worst = 0.0
    for _ in range(30):
        X = rng.normal(size=(120, 3))
        y = (X[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(np.float64)
        t = DecisionTreeCART(max_bins=8, min_samples_leaf=3)
        t.n_features_ = 3
        t._fit_bins(X)
        Xb = t._bin(X)
        idx = np.arange(120)
        gain, j, b = t._best_split(Xb, y, idx)

        brute = 0.0
        for jj, edges in enumerate(t.bin_edges_):
            for bb in range(len(edges)):
                m = Xb[:, jj] <= bb
                nl, nr = int(m.sum()), int((~m).sum())
                if nl < 3 or nr < 3:
                    continue
                g = (
                    _gini_brute(y)
                    - nl / 120 * _gini_brute(y[m])
                    - nr / 120 * _gini_brute(y[~m])
                )
                brute = max(brute, g)
        worst = max(worst, abs(gain - brute))
    assert worst < 1e-12, f"pencarian split menyimpang hingga {worst}"
    print(f"  _best_split == enumerasi naif Gini (galat maks {worst:.2e}, 30 kasus)")

    # 2. threshold nilai asli wajib setara dengan kode bin, kalau tidak prediksi
    #    di data training tidak akan cocok dengan daun tempat sampel dibangun
    X = rng.normal(size=(600, 4))
    # aturan konjungtif dua fitur, sebuah kotak sejajar sumbu. Sengaja bukan XOR
    # murni, karena pada XOR setiap split tunggal memberi penurunan Gini nol dan
    # CART yang serakah memang berhenti di akar. Itu sifat algoritmanya, bukan bug.
    y = ((X[:, 0] > 0.3) & (X[:, 1] > -0.2)).astype(np.int64)
    t = DecisionTreeCART(max_depth=6, min_samples_leaf=5).fit(X, y)
    leaves = t.apply(X)
    cnt = np.bincount(leaves, minlength=t.n_nodes)
    is_leaf = t.feature_ < 0
    assert np.array_equal(cnt[is_leaf], t.n_samples_[is_leaf]), (
        "threshold nilai asli tidak setara dengan kode bin"
    )
    print(f"  isi daun saat prediksi == saat pembangunan ({t.n_leaves} daun)")

    # 3. aturan kotak wajib terpelajari nyaris sempurna
    acc = (t.predict(X) == y).mean()
    assert acc > 0.98, f"gagal mempelajari aturan kotak, akurasi {acc}"
    print(f"  aturan kotak dua fitur: akurasi {acc:.4f}, depth {t.depth}")

    # 4. batasan struktur wajib dipatuhi
    t2 = DecisionTreeCART(max_depth=4, min_samples_leaf=40).fit(X, y)
    assert t2.depth <= 4, t2.depth
    assert t2.n_samples_[t2.feature_ < 0].min() >= 40, "min_samples_leaf dilanggar"
    print(f"  max_depth dan min_samples_leaf dipatuhi (depth {t2.depth}, "
          f"daun terkecil {t2.n_samples_[t2.feature_ < 0].min()})")

    # 5. probabilitas wajib di [0, 1] dan setiap baris mendarat di daun
    p = t.predict_proba(rng.normal(size=(50, 4)))
    assert p.min() >= 0.0 and p.max() <= 1.0 and np.isfinite(p).all()

    # 6. fitur yang tidak relevan tidak boleh mendominasi importance
    imp = t.feature_importances_
    assert imp[:2].sum() > 0.9, imp
    print(f"  feature_importances_ menunjuk dua fitur yang benar ({imp[:2].sum():.3f})")

    # 7. pohon satu kelas tidak boleh dipecah sama sekali
    t3 = DecisionTreeCART().fit(X, np.zeros(600, dtype=np.int64))
    assert t3.n_nodes == 1 and t3.predict_proba(X).max() == 0.0

    # 8. ekspor wajib jalan dan menyebut nama fitur
    txt = t2.export_text(["a", "b", "c", "d"])
    assert "a <=" in txt and "daun" in txt
    assert t2.export_dot(["a", "b", "c", "d"]).startswith("digraph Tree {")

    print("tree.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
