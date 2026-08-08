"""Skema eksperimen ST1.9.

Menjalankan seluruh eksperimen yang diminta lalu menyimpan hasilnya sebagai CSV
di ``results/``.  Notebook membaca CSV tersebut, jadi notebook bisa dibuka ulang
tanpa harus menjalankan ulang semuanya.

    python -m src.local_search.experiments
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .genetic import genetic_algorithm
from .hill_climbing import random_restart, sideways_move, steepest_ascent, stochastic
from .problem import load_instance
from .simulated_annealing import simulated_annealing

N_SEED = 10          # banyaknya run per algoritma pada eksperimen utama
N_SEED_PARAM = 3     # banyaknya run per konfigurasi pada studi parameter GA

ALGOS = {
    "Steepest-Ascent HC": steepest_ascent,
    "Sideways Move HC": sideways_move,
    "Stochastic HC": stochastic,
    "Random Restart HC": random_restart,
    "Simulated Annealing": simulated_annealing,
    "Genetic Algorithm": genetic_algorithm,
}


def _row(res, **extra) -> dict:
    """Satu baris ringkasan dari sebuah SearchResult."""
    e = res.extra
    return {
        "algoritma": res.algorithm,
        "seed": e.get("seed"),
        "h_awal": res.initial_h,
        "h_akhir": res.final_h,
        "h_rujukan": res.reference_h,
        "rasio_rujukan": res.reference_h / res.final_h if res.final_h else np.nan,
        "feasible": res.is_feasible,
        "iterasi": res.n_iterations,
        "durasi": res.duration_sec,
        "sideways_used": e.get("sideways_used"),
        "n_restart": e.get("n_restart"),
        "iters_per_restart": e.get("iters_per_restart"),
        "accepted": e.get("accepted"),
        "stuck_count": e.get("stuck_count"),
        "T0": e.get("T0"),
        "pop_size": e.get("pop_size"),
        "n_generations": e.get("n_generations"),
        **extra,
    }


def main_comparison(inst, n_seed: int = N_SEED) -> tuple[pd.DataFrame, dict]:
    """Tiap algoritma dijalankan ``n_seed`` kali pada instance yang sama."""
    rows, kept = [], {}
    for name, fn in ALGOS.items():
        runs = []
        for s in range(n_seed):
            r = fn(inst, seed=s)
            rows.append(_row(r))
            runs.append(r)
        # simpan run dengan h akhir median untuk dipakai sebagai contoh di dokumen
        kept[name] = runs[int(np.argsort([r.final_h for r in runs])[len(runs) // 2])]
        print(f"  {name:<22} selesai ({n_seed} run)")
    return pd.DataFrame(rows), kept


def ga_parameter_study(inst, n_seed: int = N_SEED_PARAM) -> pd.DataFrame:
    """Studi dua arah yang diminta skema eksperimen.

    Arah pertama mengunci ``pop_size`` lalu memvariasikan ``max_generation``,
    arah kedua sebaliknya.
    """
    rows = []
    for gen in (500, 1000, 2000):
        for s in range(n_seed):
            r = genetic_algorithm(inst, seed=s, pop_size=100, max_generation=gen)
            rows.append(_row(r, studi="populasi dikunci", kontrol="pop_size=100",
                             variasi=f"max_generation={gen}"))
    print("  studi arah 1 (pop_size dikunci) selesai")
    for pop in (50, 100, 300):
        for s in range(n_seed):
            r = genetic_algorithm(inst, seed=s, pop_size=pop, max_generation=2000)
            rows.append(_row(r, studi="generasi dikunci", kontrol="max_generation=2000",
                             variasi=f"pop_size={pop}"))
    print("  studi arah 2 (max_generation dikunci) selesai")
    return pd.DataFrame(rows)


def ga_selection_study(inst, n_seed: int = 5) -> pd.DataFrame:
    """Interaksi skema selection dengan laju mutasi.

    Roulette wheel kehilangan daya beda ketika rentang fitness didominasi
    sebaran banyaknya pelanggaran hard, jadi eksperimen ini memeriksa apakah
    menaikkan mutasi menolong atau justru memperburuk pada masing-masing skema.
    """
    rows = []
    for sel in ("roulette", "tournament"):
        for pm in (0.2, 0.8):
            for s in range(n_seed):
                r = genetic_algorithm(inst, seed=s, pop_size=100, max_generation=2000,
                                      selection=sel, p_mutation=pm)
                rows.append(_row(r, selection=sel, p_mutation=pm))
            print(f"  selection={sel:<10} p_mutation={pm} selesai")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, by="algoritma") -> pd.DataFrame:
    g = df.groupby(by, sort=False)
    out = pd.DataFrame({
        "run": g.size(),
        "h_akhir_mean": g["h_akhir"].mean(),
        "h_akhir_std": g["h_akhir"].std(),
        "h_akhir_best": g["h_akhir"].max(),
        "feasible": g["feasible"].sum(),
        "iterasi_mean": g["iterasi"].mean(),
        "durasi_mean": g["durasi"].mean(),
    })
    out["persen_feasible"] = 100 * out["feasible"] / out["run"]
    return out.round(2)


def main(instance: str = "instances/medium.json", out_dir: str = "results") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inst = load_instance(instance)
    print(inst.describe())
    print(f"solusi rujukan h* = {inst.reference_h:.2f}\n")

    t = time.perf_counter()
    print("[1/3] perbandingan utama")
    main_df, kept = main_comparison(inst)
    main_df.to_csv(out / "exp_main.csv", index=False)

    print("\n[2/3] studi parameter GA")
    ga_parameter_study(inst).to_csv(out / "exp_ga_param.csv", index=False)

    print("\n[3/3] studi selection GA")
    ga_selection_study(inst).to_csv(out / "exp_ga_selection.csv", index=False)

    # simpan history run median tiap algoritma untuk plot gabungan di notebook
    hist = pd.DataFrame({name: pd.Series(r.history) for name, r in kept.items()})
    hist.to_csv(out / "exp_histories.csv", index_label="iterasi")
    sa, ga = kept["Simulated Annealing"], kept["Genetic Algorithm"]
    pd.Series(sa.extra["accept_prob_history"]).to_csv(
        out / "exp_sa_acceptance.csv", index_label="iterasi", header=["move_probability"])
    pd.DataFrame({"best": ga.extra["best_history"],
                  "average": ga.extra["avg_history"]}).to_csv(
        out / "exp_ga_fitness.csv", index_label="generasi")
    np.savetxt(out / "exp_state_awal.txt", sa.initial_state, fmt="%d")
    np.savetxt(out / "exp_state_akhir.txt", sa.final_state, fmt="%d")

    print(f"\nselesai dalam {time.perf_counter() - t:.1f} detik")
    print(summarise(main_df).to_string())


if __name__ == "__main__":
    main()
