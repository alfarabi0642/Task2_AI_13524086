"""Bangkitkan tiga instance yang dikunci di docs 01 §2.2.

    python -m src.local_search.make_instances
"""

from __future__ import annotations

from pathlib import Path

from .problem import generate_instance, is_feasible, save_instance

# name, N, D, P, R, mahasiswa, cap_min, cap_max, seed
SPECS = [
    ("small", 12, 3, 2, 3, 60, 25, 60, 101),
    ("medium", 40, 5, 3, 6, 300, 40, 130, 202),
    ("large", 80, 5, 4, 8, 800, 50, 200, 303),
]


def main(out_dir: str | Path = "instances") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, d, p, r, s, cmin, cmax, seed in SPECS:
        inst = generate_instance(seed=seed, n_exams=n, n_days=d, n_periods=p,
                                 n_rooms=r, n_students=s, name=name,
                                 cap_min=cmin, cap_max=cmax)
        assert is_feasible(inst.reference_state, inst)
        path = out / f"{name}.json"
        save_instance(inst, path)
        print(f"{inst.describe()}\n    h* = {inst.reference_h:.2f}  ->  {path}")


if __name__ == "__main__":
    main()
