"""Empat varian Hill-Climbing. docs 01 §9.1.

Seluruhnya MEMAKSIMALKAN ``h``.  Pseudocode steepest-ascent mengikuti video 3
(Russell & Norvig): pilih neighbor ber-``h`` tertinggi, berhenti ketika
``h(neighbor) <= h(current)``.
"""

from __future__ import annotations

import time

import numpy as np

from .problem import (EPS, Instance, State, best_neighbor, is_feasible,
                      random_neighbor, random_state, state_value)
from .result import SearchResult


def _run_ascent(inst: Instance, rng: np.random.Generator, x0: State,
                max_sideways: int, max_iter: int) -> tuple[State, list[float], int, int]:
    """Inti bersama steepest-ascent dan sideways move.

    ``max_sideways = 0`` -> steepest-ascent murni (terminasi pada ``delta <= 0``).
    ``max_sideways > 0`` -> operator terminasi berubah dari ``<=`` menjadi ``<``,
    yaitu neighbor bernilai SAMA tetap diterima (video 3), dibatasi agar tidak
    berputar selamanya pada flat local maximum.
    """
    x = x0.copy()
    h = state_value(x, inst)
    history, sideways, used = [h], 0, 0
    for _ in range(max_iter):
        y, d = best_neighbor(x, inst, rng)
        if d > EPS:                                  # neighbor lebih baik
            sideways = 0
        elif abs(d) <= EPS and sideways < max_sideways:  # sideways move
            sideways += 1
            used += 1
        else:                                        # kondisi terminasi
            break
        x, h = y, h + d
        history.append(h)
    return x, history, len(history) - 1, used


def steepest_ascent(inst: Instance, seed: int = 42, max_iter: int = 100_000,
                    rng: np.random.Generator | None = None,
                    x0: State | None = None) -> SearchResult:
    rng = rng if rng is not None else np.random.default_rng(seed)
    x0 = random_state(inst, rng) if x0 is None else x0
    t = time.perf_counter()
    xf, hist, n_it, _ = _run_ascent(inst, rng, x0, max_sideways=0, max_iter=max_iter)
    return SearchResult.build("Steepest-Ascent HC", inst, x0, xf, hist, n_it,
                              time.perf_counter() - t, seed=seed)


def sideways_move(inst: Instance, seed: int = 42, max_sideways: int = 100,
                  max_iter: int = 100_000, rng: np.random.Generator | None = None,
                  x0: State | None = None) -> SearchResult:
    rng = rng if rng is not None else np.random.default_rng(seed)
    x0 = random_state(inst, rng) if x0 is None else x0
    t = time.perf_counter()
    xf, hist, n_it, used = _run_ascent(inst, rng, x0, max_sideways, max_iter)
    return SearchResult.build("Sideways Move HC", inst, x0, xf, hist, n_it,
                              time.perf_counter() - t, seed=seed,
                              max_sideways=max_sideways, sideways_used=used)


def stochastic(inst: Instance, seed: int = 42, max_iter: int = 20_000,
               rng: np.random.Generator | None = None,
               x0: State | None = None) -> SearchResult:
    """Neighbor = SATU successor random; pindah hanya jika lebih baik (video 3)."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    x0 = random_state(inst, rng) if x0 is None else x0
    t = time.perf_counter()
    x = x0.copy()
    h = state_value(x, inst)
    history, accepted = [h], 0
    for _ in range(max_iter):
        y, d = random_neighbor(x, inst, rng)
        if d > EPS:
            x, h = y, h + d
            accepted += 1
        history.append(h)
    return SearchResult.build("Stochastic HC", inst, x0, x, history, max_iter,
                              time.perf_counter() - t, seed=seed, accepted=accepted,
                              rejected=max_iter - accepted)


def random_restart(inst: Instance, seed: int = 42, max_restart: int = 10,
                   max_iter: int = 100_000,
                   rng: np.random.Generator | None = None) -> SearchResult:
    """Rangkaian steepest-ascent **sampai ditemukan solusi** (video 3).

    ``max_restart`` hanyalah batas atas praktis; pencarian berhenti lebih awal
    begitu sebuah state feasible ditemukan.

    Catatan untuk plot: ``history`` adalah **sambungan** history seluruh restart,
    jadi ia turun tajam tepat di batas antar restart (tiap restart mulai dari
    state random baru).  Bentuk bergerigi itu memang yang ingin diperlihatkan;
    monotonisitas hanya berlaku di dalam satu segmen restart.  Panjang tiap
    segmen ada di ``extra["iters_per_restart"]``.
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    t = time.perf_counter()
    best_x = best_h = first_x = None
    history: list[float] = []
    iters_per_restart: list[int] = []

    for k in range(max_restart):
        x0 = random_state(inst, rng)
        if first_x is None:
            first_x = x0
        xf, hist, n_it, _ = _run_ascent(inst, rng, x0, max_sideways=0, max_iter=max_iter)
        h = state_value(xf, inst)
        history.extend(hist)                  # sambung -> kurva bergerigi antar restart
        iters_per_restart.append(n_it)
        if best_h is None or h > best_h:
            best_x, best_h = xf, h
        if is_feasible(xf, inst):
            break

    # history disambung dari beberapa restart sehingga nilai terakhirnya adalah
    # restart TERAKHIR, belum tentu yang terbaik. Sejajarkan dengan final_state.
    history.append(best_h)
    return SearchResult.build("Random Restart HC", inst, first_x, best_x, history,
                              sum(iters_per_restart), time.perf_counter() - t, seed=seed,
                              n_restart=len(iters_per_restart), max_restart=max_restart,
                              iters_per_restart=iters_per_restart)


def _selfcheck() -> None:
    from .problem import generate_instance

    # Instance sengaja dibuat cukup sulit sehingga random_restart benar-benar
    # melakukan restart berkali-kali.  Pada instance mudah, restart pertama sudah
    # feasible sehingga jalur multi-restart tidak pernah tereksekusi dan uji di
    # bawah lolos secara semu.
    inst = generate_instance(seed=1, n_exams=40, n_days=5, n_periods=3,
                             n_rooms=6, n_students=300, name="hc-check")

    for fn in (steepest_ascent, sideways_move, stochastic, random_restart):
        r = fn(inst, seed=7)
        assert r.final_h >= r.initial_h - 1e-9, f"{r.algorithm} memperburuk h"
        assert abs(max(r.history) - r.final_h) < 1e-6, (
            f"{r.algorithm}: final_h bukan nilai terbaik yang pernah dikunjungi"
        )
        print(f"  {r.summary()}")

    # Ketiga varian run-tunggal tidak pernah pindah ke state yang lebih buruk,
    # sehingga history-nya WAJIB monoton tidak menurun.
    for fn in (steepest_ascent, sideways_move, stochastic):
        r = fn(inst, seed=7)
        assert all(b >= a - 1e-9 for a, b in zip(r.history, r.history[1:])), (
            f"{r.algorithm}: history tidak monoton tidak-menurun"
        )
    print("  history monoton tidak-menurun (steepest, sideways, stochastic)")

    # Random Restart BUKAN pengecualian dari aturan itu: history-nya adalah
    # sambungan beberapa run, sehingga turun tepat di batas antar restart.
    # Yang wajib dijamin: monoton DI DALAM tiap segmen restart.
    r = random_restart(inst, seed=7)
    n_restart, iters = r.extra["n_restart"], r.extra["iters_per_restart"]
    assert n_restart > 1, "instance terlalu mudah - jalur multi-restart tak teruji"
    off, boundaries = 0, set()
    for k, n_it in enumerate(iters):
        seg = r.history[off:off + n_it + 1]
        assert all(b >= a - 1e-9 for a, b in zip(seg, seg[1:])), (
            f"restart ke-{k}: segmen tidak monoton"
        )
        off += n_it
        boundaries.add(off)   # transisi keluar dari segmen ini
        off += 1
    assert off == len(r.history) - 1, (
        f"panjang history ({len(r.history)}) tidak cocok dengan iters_per_restart"
    )
    # Invarian yang tepat: setiap penurunan HANYA boleh terjadi di batas antar
    # restart. Toleransi dibuat relatif karena nilai di dalam segmen berasal dari
    # akumulasi delta sedangkan ekor dihitung ulang dari nol, sehingga keduanya
    # bisa berbeda ~1e-8 pada nilai berorde 1e6 (murni galat pembulatan).
    drops = [i for i, (a, b) in enumerate(zip(r.history, r.history[1:]))
             if b < a - max(1e-9, abs(a) * 1e-9)]
    assert set(drops) <= boundaries, (
        f"ada penurunan di luar batas restart pada indeks {set(drops) - boundaries}"
    )
    print(f"  random restart: {n_restart} restart, tiap segmen monoton, "
          f"{len(drops)} penurunan dan semuanya tepat di batas antar restart")

    # steepest-ascent WAJIB berhenti di local maximum: tidak ada successor lebih baik
    from .problem import best_neighbor as bn
    r = steepest_ascent(inst, seed=3)
    _, d = bn(r.final_state, inst, np.random.default_rng(0))
    assert d <= EPS, f"berhenti padahal masih ada successor lebih baik (delta={d})"

    # sideways tidak boleh lebih buruk daripada steepest pada seed yang sama
    wins = sum(sideways_move(inst, seed=s).final_h >= steepest_ascent(inst, seed=s).final_h
               for s in range(10))
    assert wins >= 7, f"sideways kalah dari steepest pada {10 - wins}/10 seed"
    print(f"  sideways >= steepest pada {wins}/10 seed")
    print("hill_climbing.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
