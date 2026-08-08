"""CLI proof of concept. docs 01 §10.

    python -m src.local_search.main --algo sa --instance instances/medium.json --seed 42 --plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import viz
from .genetic import genetic_algorithm
from .hill_climbing import random_restart, sideways_move, steepest_ascent, stochastic
from .problem import load_instance
from .result import SearchResult
from .simulated_annealing import simulated_annealing

ALGORITHMS = {
    "steepest": steepest_ascent,
    "sideways": sideways_move,
    "stochastic": stochastic,
    "restart": random_restart,
    "sa": simulated_annealing,
    "ga": genetic_algorithm,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.local_search.main",
        description="Local search untuk Penjadwalan Ujian Akhir Semester.",
    )
    p.add_argument("--algo", required=True, choices=sorted(ALGORITHMS),
                   help="algoritma yang dijalankan")
    p.add_argument("--instance", required=True, help="berkas instance JSON")
    p.add_argument("--seed", type=int, default=42, help="seed RNG (default 42)")
    p.add_argument("--plot", action="store_true", help="simpan grafik dan CSV history")
    p.add_argument("--out", default="results", help="direktori keluaran (default results/)")
    p.add_argument("--quiet", action="store_true", help="hanya cetak ringkasan satu baris")
    g = p.add_argument_group("parameter algoritma (memakai default docs 01 §9 bila kosong)")
    g.add_argument("--max-sideways", type=int, help="sideways: batas sideways berturut-turut")
    g.add_argument("--max-iter", type=int, help="stochastic / sa: batas iterasi")
    g.add_argument("--max-restart", type=int, help="restart: batas jumlah restart")
    g.add_argument("--alpha", type=float, help="sa: laju pendinginan geometric")
    g.add_argument("--t-min", type=float, help="sa: ambang terminasi (pendekatan T = 0)")
    g.add_argument("--pop-size", type=int, help="ga: ukuran populasi")
    g.add_argument("--max-generation", type=int, help="ga: jumlah generasi")
    g.add_argument("--p-crossover", type=float, help="ga: peluang crossover")
    g.add_argument("--p-mutation", type=float, help="ga: peluang mutasi per anak")
    g.add_argument("--elitism", type=int, help="ga: jumlah elit (0 = versi kuliah persis)")
    return p


_PARAMS = {
    "sideways": ["max_sideways"],
    "stochastic": ["max_iter"],
    "restart": ["max_restart"],
    "sa": ["max_iter", "alpha", "t_min"],
    "ga": ["pop_size", "max_generation", "p_crossover", "p_mutation", "elitism"],
}


def run(args: argparse.Namespace) -> SearchResult:
    inst = load_instance(args.instance)
    kwargs = {k: getattr(args, k) for k in _PARAMS.get(args.algo, [])
              if getattr(args, k, None) is not None}
    if not args.quiet:
        print(f"Instance : {inst.describe()}")
        if inst.reference_h is not None:
            print(f"           solusi rujukan h* = {inst.reference_h:.2f}")
        print(f"Algoritma: {args.algo}  seed={args.seed}"
              + (f"  {kwargs}" if kwargs else ""))
        print()

    res = ALGORITHMS[args.algo](inst, seed=args.seed, **kwargs)
    if not args.quiet:
        _report(res, inst)
    else:
        print(res.summary())
    if args.plot:
        _save_artifacts(res, inst, args)
    return res


def _report(res: SearchResult, inst) -> None:
    print(f"=== STATE AWAL (h = {res.initial_h:.2f}) ===")
    print(viz.render_state(res.initial_state, inst), "\n")
    print(viz.render_progress(res), "\n")
    print(f"=== STATE AKHIR (h = {res.final_h:.2f}) ===")
    print(viz.render_state(res.final_state, inst), "\n")
    print(viz.render_breakdown(res.final_state, inst), "\n")
    extra = viz.render_extra(res)
    if extra:
        print(extra, "\n")
    print(f"{'iterasi':<24}: {res.n_iterations}")
    print(f"{'durasi':<24}: {res.duration_sec:.2f} s")


def _save_artifacts(res: SearchResult, inst, args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.algo}_{inst.name}_{args.seed}"
    saved = [viz.plot_history([res], out / f"{stem}.png",
                              f"{res.algorithm} - {inst.name} (seed {args.seed})"),
             viz.save_history_csv(res, out / f"{stem}.csv")]
    if args.algo == "sa":
        saved.append(viz.plot_sa_acceptance(res, out / f"{stem}_acceptance.png"))
    if args.algo == "ga":
        saved.append(viz.plot_ga_fitness(res, out / f"{stem}_fitness.png"))
    print(f"{'tersimpan':<24}: " + ", ".join(str(s) for s in saved))


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
