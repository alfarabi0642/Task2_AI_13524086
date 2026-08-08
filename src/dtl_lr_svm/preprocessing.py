"""Pemuatan data dan pembentukan matriks fitur.

Datanya bersih, tidak ada missing value dan tidak ada baris duplikat, jadi modul
ini pendek. Satu hal yang wajib dijaga, statistik standardisasi dihitung **hanya
dari fold training**. Menghitungnya dari seluruh data adalah kebocoran, dan
gejalanya skor CV terlihat bagus tetapi leaderboard jatuh.

pandas hanya dipakai untuk membaca CSV. Seluruh perhitungan model berjalan di
atas array numpy yang dihasilkan :func:`build_features`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TARGET = "loan_status"
ID_COL = "person_id"

#: Fitur numerik, dipakai apa adanya.
NUM_COLS = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
]

#: Kategorikal berkardinalitas 2, di-encode jadi 0 dan 1. Nilai yang tercantum
#: dipetakan ke 1.
BIN_COLS = {"person_gender": "male", "previous_loan_defaults_on_file": "Yes"}

#: Kategorikal berkardinalitas > 2, di-one-hot penuh. Keempat kolomnya
#: dipertahankan (tidak drop-first) karena pohon memilih split per kolom dan
#: menjatuhkan satu level justru menghalanginya memisahkan level itu langsung.
CAT_COLS = ["person_home_ownership"]


def load_raw(data_dir: str | Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Baca train, test, dan sample_submission apa adanya."""
    d = Path(data_dir)
    return (
        pd.read_csv(d / "train.csv"),
        pd.read_csv(d / "test.csv"),
        pd.read_csv(d / "sample_submission.csv"),
    )


def build_features(
    df: pd.DataFrame, categories: dict[str, list] | None = None
) -> tuple[np.ndarray, list[str], dict[str, list]]:
    """DataFrame mentah -> matriks fitur float64.

    ``categories`` berisi daftar level one-hot per kolom kategorikal. Panggil
    tanpa argumen pada train untuk menurunkannya, lalu teruskan hasilnya saat
    memproses test supaya urutan kolomnya persis sama. Level yang tidak dikenal
    menghasilkan baris nol pada blok one-hot kolom tersebut.
    """
    cats = dict(categories) if categories else {}
    cols, names = [], []

    for c in NUM_COLS:
        cols.append(df[c].to_numpy(dtype=np.float64))
        names.append(c)

    for c, positive in BIN_COLS.items():
        cols.append((df[c].to_numpy() == positive).astype(np.float64))
        names.append(f"{c}={positive}")

    for c in CAT_COLS:
        if c not in cats:
            cats[c] = sorted(df[c].unique().tolist())
        v = df[c].to_numpy()
        for level in cats[c]:
            cols.append((v == level).astype(np.float64))
            names.append(f"{c}={level}")

    return np.column_stack(cols), names, cats


def get_target(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET].to_numpy(dtype=np.int64)


class Standardizer:
    """z = (x - mean) / sd, dengan statistik dari data yang di-``fit`` saja.

    Kolom berdeviasi nol (misalnya level one-hot yang tidak muncul di sebuah
    fold) dibiarkan apa adanya, bukan dibagi nol.
    """

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd = np.where(self.sd == 0, 1.0, self.sd)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def load_dataset(data_dir: str | Path = DATA_DIR):
    """Jalur singkat, langsung ke ``(X, y, X_test, id_test, names, sample)``."""
    train, test, sample = load_raw(data_dir)
    X, names, cats = build_features(train)
    X_test, _, _ = build_features(test, cats)
    return X, get_target(train), X_test, test[ID_COL].to_numpy(), names, sample


def _selfcheck() -> None:
    X, y, X_test, id_test, names, sample = load_dataset()

    assert X.shape == (28800, len(names)), X.shape
    assert X_test.shape[1] == X.shape[1], "kolom train dan test wajib sama"
    assert len(id_test) == 7200 and np.array_equal(id_test, sample[ID_COL].to_numpy())
    assert np.isfinite(X).all() and np.isfinite(X_test).all(), "ada NaN atau inf"
    assert set(np.unique(y)) == {0, 1}
    print(f"  {X.shape[0]} baris train, {X_test.shape[0]} test, {len(names)} fitur")
    print(f"  sebaran kelas {np.bincount(y).tolist()}")

    # one-hot wajib eksklusif, tepat satu level aktif per baris
    oh = [i for i, n in enumerate(names) if n.startswith("person_home_ownership=")]
    assert np.all(X[:, oh].sum(axis=1) == 1.0), "one-hot bocor atau ada level asing"

    # temuan yang menentukan segalanya, defaults=Yes tidak pernah disetujui
    d = X[:, names.index("previous_loan_defaults_on_file=Yes")] == 1.0
    assert y[d].sum() == 0, "aturan default ternyata tidak deterministik lagi"
    print(f"  defaults=Yes: {d.sum()} baris, {y[d].mean():.1%} disetujui")
    print(f"  defaults=No : {(~d).sum()} baris, {y[~d].mean():.1%} disetujui")

    # standardisasi wajib memakai statistik fitting saja
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    tr, va = idx[:20000], idx[20000:]
    st = Standardizer().fit(X[tr])
    assert abs(st.transform(X[tr]).mean()) < 1e-10
    assert abs(st.transform(X[tr]).std(axis=0).mean() - 1.0) < 1e-10
    # statistiknya wajib berasal dari fold training saja, bukan seluruh data
    assert not np.allclose(st.mu, Standardizer().fit(X).mu), "mu ikut seluruh data"
    assert np.isfinite(st.transform(X[va])).all()

    print("preprocessing.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
