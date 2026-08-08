"""Latih model final from scratch dan hasilkan CSV untuk Kaggle.

Hanya memakai pandas, numpy, dan implementasi sendiri. Tidak ada sklearn di
jalur yang membentuk prediksi, dan setiap CSV berasal dari satu model tunggal.

Kandidat final adalah pohon. Parameter dan threshold-nya dibaca dari
``results/ml_final.json``, yaitu hasil pemilihan repeated cross validation di
:mod:`src.dtl_lr_svm.tuning`.

    .venv/Scripts/python.exe -m src.dtl_lr_svm.submit --model tree

Dua model linear juga bisa dihasilkan, gunanya melengkapi tabel CV lawan
leaderboard untuk ketiga algoritma.

    .venv/Scripts/python.exe -m src.dtl_lr_svm.submit --model logreg
    .venv/Scripts/python.exe -m src.dtl_lr_svm.submit --model svm

Berkas Graphviz pohon final ditulis lewat flag terpisah, memakai spesifikasi
yang sama dengan submission.

    .venv/Scripts/python.exe -m src.dtl_lr_svm.submit --export-dot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .logreg import LogisticRegressionScratch
from .preprocessing import ID_COL, TARGET, Standardizer, load_dataset
from .svm import LinearSVMPegasos
from .tree import DecisionTreeCART
from .validation import cross_validate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "results" / "ml_final.json"
DEFAULT_OUTPUT = ROOT / "submission.csv"
DEFAULT_DOT = ROOT / "results" / "tree_cart.dot"


def load_tree_spec(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Baca dan periksa spesifikasi model final hasil tuning."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} belum ada. Jalankan python -m src.dtl_lr_svm.tuning lebih dulu"
        )
    spec = json.loads(p.read_text(encoding="utf-8"))
    if spec.get("schema_version") != 1 or spec.get("model") != "tree":
        raise ValueError("spesifikasi model final tidak dikenali")

    allowed = {
        "max_depth", "min_samples_split", "min_samples_leaf",
        "min_impurity_decrease", "max_bins", "random_state",
    }
    params = spec.get("params")
    if not isinstance(params, dict) or not params or not set(params) <= allowed:
        raise ValueError("parameter CART pada spesifikasi model final tidak valid")
    threshold = spec.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold pada spesifikasi model final tidak valid")
    return spec


def validate_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Tolak CSV yang tidak persis mengikuti kontrak kompetisi."""
    expected = [ID_COL, TARGET]
    if list(sub.columns) != expected:
        raise ValueError(f"kolom wajib {expected}, ditemukan {list(sub.columns)}")
    if len(sub) != len(sample):
        raise ValueError(f"jumlah baris wajib {len(sample)}, ditemukan {len(sub)}")
    if not np.array_equal(sub[ID_COL].to_numpy(), sample[ID_COL].to_numpy()):
        raise ValueError("urutan person_id berbeda dari sample_submission.csv")
    if sub[ID_COL].duplicated().any():
        raise ValueError("person_id pada submission tidak unik")
    labels = set(sub[TARGET].dropna().unique().tolist())
    if sub[TARGET].isna().any() or not labels <= {0, 1}:
        raise ValueError(f"loan_status wajib hanya 0 atau 1, ditemukan {labels}")


def _write(pred: np.ndarray, id_test: np.ndarray, sample: pd.DataFrame,
           output_path: str | Path, keterangan: dict) -> Path:
    """Validasi, tulis, lalu validasi ulang berkas yang benar-benar tertulis."""
    sub = pd.DataFrame({ID_COL: id_test, TARGET: pred})
    validate_submission(sub, sample)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)

    # baca ulang berkas yang benar-benar akan diunggah
    validate_submission(pd.read_csv(out), sample)

    print("submission OK")
    for k, v in keterangan.items():
        print(f"  {k:<11} {v}")
    print(f"  {'prediksi 1':<11} {int(pred.sum())} dari {len(pred)} ({pred.mean():.2%})")
    print(f"  {'output':<11} {out}")
    return out


def generate_tree_submission(
    config_path: str | Path = DEFAULT_CONFIG,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> Path:
    """Fit CART pada seluruh train, prediksi test, validasi, lalu tulis CSV."""
    spec = load_tree_spec(config_path)
    X, y, X_test, id_test, _, sample = load_dataset()

    model = DecisionTreeCART(**spec["params"]).fit(X, y)
    thr = float(spec["threshold"])
    pred = (model.predict_proba(X_test) >= thr).astype(np.int64)

    return _write(pred, id_test, sample, output_path, {
        "model": f"DecisionTreeCART({spec['params']})",
        "threshold": f"{thr:.6f} (median OOF, dari ml_final.json)",
        "struktur": f"{model.n_nodes} node, {model.n_leaves} daun, depth {model.depth}",
    })


def export_tree_dot(
    config_path: str | Path = DEFAULT_CONFIG,
    output_path: str | Path = DEFAULT_DOT,
) -> Path:
    """Tulis berkas Graphviz dari spesifikasi model final di ``ml_final.json``."""
    spec = load_tree_spec(config_path)
    X, y, _, _, names, _ = load_dataset()

    model = DecisionTreeCART(**spec["params"]).fit(X, y)
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(model.export_dot(names, max_depth=3), encoding="utf-8")

    print("dot OK")
    print(f"  {'model':<11} DecisionTreeCART({spec['params']})")
    print(f"  {'struktur':<11} {model.n_nodes} node, {model.n_leaves} daun, "
          f"depth {model.depth}")
    print(f"  {'output':<11} {out}")
    return out


#: Titik terbaik kedua model linear menurut tahap 5 di ``results/ml_tuning.csv``.
LINEAR = {
    "logreg": (
        "LogisticRegressionScratch(lr=0.5, n_iter=2000, class_weight=balanced)",
        lambda: LogisticRegressionScratch(
            lr=0.5, n_iter=2000, class_weight="balanced", tol=0),
    ),
    "svm": (
        "LinearSVMPegasos(lambda_=1e-3, epochs=20)",
        lambda: LinearSVMPegasos(lambda_=1e-3, epochs=20),
    ),
}


def generate_linear_submission(kind: str, output_path: str | Path) -> Path:
    """Fit LR atau SVM pada seluruh train, prediksi test, lalu tulis CSV.

    Threshold diambil dari cross validation, bukan dari prediksi model terhadap
    data yang sudah dilihatnya. Standardizer terakhir di-fit pada seluruh train.
    """
    nama, buat = LINEAR[kind]
    X, y, X_test, id_test, _, sample = load_dataset()

    res = cross_validate(buat, X, y, standardize=True)
    st = Standardizer().fit(X)
    model = buat().fit(st.transform(X), y)
    thr = res["threshold"]
    pred = (model.predict_proba(st.transform(X_test)) >= thr).astype(np.int64)

    return _write(pred, id_test, sample, output_path, {
        "model": nama,
        "threshold": f"{thr:.6f} (dari prediksi out-of-fold)",
        "cv": f"macro F1 {res['cv_mean']:.5f} +- {res['cv_std']:.5f}",
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hasilkan submission Kaggle dari satu model buatan sendiri"
    )
    parser.add_argument("--model", choices=["tree", "logreg", "svm"], default="tree")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="hanya dipakai oleh --model tree")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--export-dot", action="store_true",
                        help="tulis results/tree_cart.dot dari model final, "
                             "bukan CSV submission")
    args = parser.parse_args()

    if args.export_dot:
        export_tree_dot(args.config, args.output or DEFAULT_DOT)
    elif args.model == "tree":
        generate_tree_submission(args.config, args.output or DEFAULT_OUTPUT)
    else:
        default = ROOT / f"submission_{args.model}.csv"
        generate_linear_submission(args.model, args.output or default)


if __name__ == "__main__":
    main()
