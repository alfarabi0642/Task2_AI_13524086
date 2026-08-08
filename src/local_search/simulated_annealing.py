"""Simulated Annealing. docs 01 §9.2.

Mengikuti pseudocode video 4:
``dE = h(next) - h(current)``; terima langsung bila ``dE > 0``, selain itu terima
dengan *move probability* ``e^(dE/T)``.  Tidak ada cabang khusus untuk ``dE = 0``
karena ``e^0 = 1`` sudah membuatnya selalu diterima.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .problem import (EPS, Instance, State, random_neighbor, random_state,
                      state_value)
from .result import SearchResult

#: exp() underflow ke 0 di bawah nilai ini; hindari OverflowError math.exp.
_EXP_FLOOR = -700.0


def calibrate_t0(inst: Instance, rng: np.random.Generator, n_samples: int = 1000,
                 target_accept: float = 0.8) -> float:
    """``T0 = -mean|dE| / ln(target)`` sehingga move probability awal ~ 0.8.

    Sampel diambil sambil melakukan random walk, bukan dari satu state saja,
    agar besaran ``dE`` mewakili landscape secara keseluruhan.
    """
    x = random_state(inst, rng)
    worsening = []
    for _ in range(n_samples):
        x, d = random_neighbor(x, inst, rng)
        if d < -EPS:
            worsening.append(-d)
    if not worsening:
        return 1.0
    return float(np.mean(worsening) / -math.log(target_accept))


def simulated_annealing(inst: Instance, seed: int = 42, alpha: float = 0.9995,
                        max_iter: int = 50_000, t_min: float = 1e-4,
                        t0: float | None = None,
                        rng: np.random.Generator | None = None,
                        x0: State | None = None) -> SearchResult:
    rng = rng if rng is not None else np.random.default_rng(seed)
    t0 = calibrate_t0(inst, rng) if t0 is None else t0
    x0 = random_state(inst, rng) if x0 is None else x0

    start = time.perf_counter()
    x = x0.copy()
    h = state_value(x, inst)
    history, accept_prob_history = [h], []
    stuck_count = 0          # move MEMBURUK yang diterima -> lolos dari local maximum
    temperature = t0
    it = 0

    for it in range(1, max_iter + 1):
        if temperature < t_min:      # pendekatan praktis dari T = 0 (docs 01 §9.2)
            it -= 1
            break
        y, d = random_neighbor(x, inst, rng)
        if d > 0:
            x, h = y, h + d
        else:
            p = 0.0 if d / temperature < _EXP_FLOOR else math.exp(d / temperature)
            accept_prob_history.append(p)
            if rng.random() < p:
                x, h = y, h + d
                if d < -EPS:
                    stuck_count += 1
        temperature *= alpha
        history.append(h)

    return SearchResult.build("Simulated Annealing", inst, x0, x, history, it,
                              time.perf_counter() - start, seed=seed, T0=t0,
                              alpha=alpha, T_final=temperature,
                              stuck_count=stuck_count,
                              accept_prob_history=accept_prob_history)


def _selfcheck() -> None:
    from .problem import generate_instance

    inst = generate_instance(seed=1, n_exams=12, n_days=3, n_periods=2,
                             n_rooms=3, n_students=60, name="sa-check")
    rng = np.random.default_rng(0)

    # 1. kalibrasi T0 harus benar-benar menghasilkan peluang terima ~ 0.8
    t0 = calibrate_t0(inst, rng)
    x = random_state(inst, np.random.default_rng(1))
    probs = [math.exp(d / t0) for _ in range(400)
             for _, d in [random_neighbor(x, inst, rng)] if d < -EPS]
    mean_p = float(np.mean(probs))
    assert 0.5 < mean_p < 0.95, f"move probability awal {mean_p:.3f}, target ~0.8"
    print(f"  T0={t0:.2f} -> move probability awal rata-rata {mean_p:.3f}")

    # 2. T0 -> 0 harus membuat SA identik dengan stochastic hill-climbing:
    #    tidak ada satu pun move memburuk yang diterima
    r = simulated_annealing(inst, seed=5, t0=1e-12, max_iter=3000)
    assert r.extra["stuck_count"] == 0, "T~0 seharusnya menolak semua move memburuk"
    assert all(b >= a - 1e-9 for a, b in zip(r.history, r.history[1:]))
    print("  T0~0 -> perilaku stochastic HC (0 move memburuk diterima)")

    # 3. T0 sangat besar harus membuat SA berperilaku seperti random walk
    r = simulated_annealing(inst, seed=5, t0=1e12, alpha=1.0, max_iter=3000)
    assert r.extra["stuck_count"] > 1000, "T besar seharusnya menerima hampir semua move"
    print(f"  T0 besar -> random walk ({r.extra['stuck_count']} move memburuk diterima)")

    # 4. pendinginan lambat harus mengalahkan pendinginan cepat
    slow = np.mean([simulated_annealing(inst, seed=s, alpha=0.9995).final_h for s in range(5)])
    fast = np.mean([simulated_annealing(inst, seed=s, alpha=0.99).final_h for s in range(5)])
    assert slow >= fast, f"pendinginan lambat ({slow:.1f}) kalah dari cepat ({fast:.1f})"
    print(f"  alpha=0.9995 ({slow:.2f}) >= alpha=0.99 ({fast:.2f})")

    print(f"  {simulated_annealing(inst, seed=7).summary()}")
    print("simulated_annealing.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
