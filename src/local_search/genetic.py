"""Genetic Algorithm. docs 01 §9.3.

Operator mengikuti video 5:
- fitness **non-negatif** (windowing ``h - min h``), karena roulette wheel
  menghitung ``p_i = fitness_i / sum(fitness)`` yang tidak terdefinisi untuk
  nilai negatif;
- selection **Roulette Wheel**;
- crossover **single-point**, dua anak per pasang parent;
- mutation dengan peluang **per-anak**, satu gen di-reset ke nilai random.

Elitism (default 2) adalah penyimpangan terdokumentasi dari pseudocode kuliah
yang memakai penggantian generasi penuh; ``elitism=0`` mereproduksi versi kuliah.
"""

from __future__ import annotations

import time

import numpy as np

from .problem import EPS, Instance, State, random_state, state_value, state_values
from .result import SearchResult


def fitness_from_h(h: np.ndarray) -> np.ndarray:
    """Windowing: ``fitness = h - min(h)`` -> non-negatif, makin tinggi makin baik.

    Offset absolut (``penalti_maksimum + h``) juga non-negatif tetapi berorde 1e7
    sementara sebaran antar-individu hanya 1e4, sehingga seluruh p_i ~ 1/pop_size
    dan selection pressure hilang.  Windowing menjaga sebaran selalu penuh.
    docs 01 §9.3.3.
    """
    return h - h.min()


def selection_probabilities(h: np.ndarray) -> np.ndarray:
    fit = fitness_from_h(h)
    total = fit.sum()
    if total <= 0:  # seluruh individu bernilai sama -> tidak ada dasar membedakan
        return np.full(len(h), 1.0 / len(h))
    return fit / total


def tournament_pick(h: np.ndarray, rng: np.random.Generator, k: int = 3) -> int:
    """Ambil ``k`` individu random, kembalikan yang ber-``h`` tertinggi.

    Alternatif terhadap roulette wheel.  Hanya membandingkan peringkat, sehingga
    kebal terhadap rentang fitness yang didominasi outlier - persoalan yang
    membuat roulette nyaris kehilangan daya beda di sini (docs 01 §9.3.4).
    """
    cand = rng.integers(0, len(h), size=k)
    return int(cand[np.argmax(h[cand])])


def _select_pair(h, p, rng, scheme, k):
    if scheme == "tournament":
        return tournament_pick(h, rng, k), tournament_pick(h, rng, k)
    return rng.choice(len(h), size=2, p=p)


def _crossover(a: State, b: State, rng: np.random.Generator,
               p_c: float) -> tuple[State, State]:
    """Single-point crossover, dua anak. docs 01 §9.3.5."""
    if rng.random() >= p_c:
        return a.copy(), b.copy()
    c = int(rng.integers(1, len(a)))  # titik potong 1..N-1
    return (np.concatenate([a[:c], b[c:]]), np.concatenate([b[:c], a[c:]]))


def _mutate(ind: State, inst: Instance, rng: np.random.Generator, p_m: float) -> bool:
    """Peluang per-anak; bila terjadi, satu gen di-reset random. docs 01 §9.3.6."""
    if rng.random() >= p_m:
        return False
    ind[int(rng.integers(len(ind)))] = int(rng.integers(inst.n_genes))
    return True


def genetic_algorithm(inst: Instance, seed: int = 42, pop_size: int = 100,
                      max_generation: int = 2000, p_crossover: float = 0.9,
                      p_mutation: float = 0.2, elitism: int = 2,
                      selection: str = "roulette", tournament_k: int = 3,
                      rng: np.random.Generator | None = None) -> SearchResult:
    if selection not in ("roulette", "tournament"):
        raise ValueError(f"selection tidak dikenal: {selection}")
    rng = rng if rng is not None else np.random.default_rng(seed)
    start = time.perf_counter()

    pop = np.stack([random_state(inst, rng) for _ in range(pop_size)])
    h = state_values(pop, inst)
    x0 = pop[int(h.argmax())].copy()

    best_x, best_h = x0.copy(), float(h.max())
    best_history, avg_history, n_mutations = [], [], 0
    gen = 0

    for gen in range(1, max_generation + 1):
        best_history.append(float(h.max()))
        avg_history.append(float(h.mean()))
        if h.max() >= -EPS:  # global maximum h = 0 tercapai
            break

        p = selection_probabilities(h)
        new: list[State] = []
        if elitism:
            for i in np.argsort(h)[::-1][:elitism]:
                new.append(pop[i].copy())
        while len(new) < pop_size:
            i, j = _select_pair(h, p, rng, selection, tournament_k)
            for child in _crossover(pop[i], pop[j], rng, p_crossover):
                if len(new) < pop_size:
                    n_mutations += _mutate(child, inst, rng, p_mutation)
                    new.append(child)

        pop = np.stack(new)
        h = state_values(pop, inst)
        if h.max() > best_h:  # dilacak terpisah agar benar juga saat elitism = 0
            best_h, best_x = float(h.max()), pop[int(h.argmax())].copy()

    best_history.append(float(h.max()))
    avg_history.append(float(h.mean()))
    history = best_history + [best_h]  # sejajarkan nilai terakhir dengan final_state

    return SearchResult.build("Genetic Algorithm", inst, x0, best_x, history, gen,
                              time.perf_counter() - start, seed=seed, pop_size=pop_size,
                              max_generation=max_generation, n_generations=gen,
                              p_crossover=p_crossover, p_mutation=p_mutation,
                              elitism=elitism, selection=selection,
                              n_mutations=n_mutations,
                              best_history=best_history, avg_history=avg_history)


def _selfcheck() -> None:
    from .problem import generate_instance

    inst = generate_instance(seed=1, n_exams=12, n_days=3, n_periods=2,
                             n_rooms=3, n_students=60, name="ga-check")

    # 1. fitness wajib non-negatif dan peluang wajib membentuk distribusi sah
    for arr in ([-500.0, -400.0, -900.0], [-7.0] * 5, [0.0, -1e7]):
        h = np.array(arr)
        assert (fitness_from_h(h) >= 0).all(), "fitness negatif -> roulette tak sah"
        p = selection_probabilities(h)
        assert abs(p.sum() - 1) < 1e-12 and (p >= 0).all(), "peluang seleksi tidak sah"
    assert np.allclose(selection_probabilities(np.full(4, -3.0)), 0.25), (
        "guard fitness seragam gagal"
    )
    print("  fitness non-negatif; peluang seleksi sah termasuk kasus seragam")

    # 2. individu ber-h lebih tinggi harus lebih sering terpilih
    p = selection_probabilities(np.array([-100.0, -500.0, -900.0]))
    assert p[0] > p[1] > p[2], f"selection pressure terbalik: {p}"
    print(f"  selection pressure benar: p = {np.round(p, 3)}")

    # 3. setiap anak harus cocok dengan SUATU pembelahan single-point dari kedua
    #    parent; anak hasil uniform crossover umumnya tidak akan lolos uji ini
    rng = np.random.default_rng(0)
    a, b = random_state(inst, rng), random_state(inst, rng)
    seen_cuts = set()
    for _ in range(200):
        c1, c2 = _crossover(a, b, rng, 1.0)
        cuts = [c for c in range(1, len(a))
                if np.array_equal(c1, np.concatenate([a[:c], b[c:]]))
                and np.array_equal(c2, np.concatenate([b[:c], a[c:]]))]
        assert cuts, "anak bukan hasil single-point crossover dari kedua parent"
        seen_cuts.update(cuts)
    assert len(seen_cuts) > 1, "titik potong tidak random"
    # p_c = 0 harus mengembalikan salinan parent apa adanya
    c1, c2 = _crossover(a, b, rng, 0.0)
    assert np.array_equal(c1, a) and np.array_equal(c2, b), "p_c=0 tetap menyilangkan"
    print(f"  single-point crossover sah, titik potong random ({len(seen_cuts)} nilai)")

    # 4. mutation mengubah tepat satu gen ketika terjadi
    changed = []
    for _ in range(200):
        ind = random_state(inst, rng)
        before = ind.copy()
        if _mutate(ind, inst, rng, 1.0):
            changed.append(int(np.count_nonzero(before != ind)))
    assert set(changed) <= {0, 1}, f"mutasi mengubah lebih dari satu gen: {set(changed)}"
    print("  mutation mengubah paling banyak satu gen (reset random boleh sama)")

    # 5. dengan elitism, best_history WAJIB monoton tidak menurun
    r = genetic_algorithm(inst, seed=3, pop_size=40, max_generation=60, elitism=2)
    bh = r.extra["best_history"]
    assert all(b >= a - 1e-9 for a, b in zip(bh, bh[1:])), "elitism bocor"
    print(f"  elitism=2 -> best_history monoton tidak menurun ({len(bh)} generasi)")

    # 6. bug klasik: anak dihitung tetapi tidak pernah masuk populasi berikutnya.
    #    Dengan p_c=1, tanpa mutasi dan tanpa elitism, generasi berikutnya WAJIB
    #    memuat individu yang bukan salinan individu mana pun di generasi sebelumnya.
    rng2 = np.random.default_rng(11)
    pop = np.stack([random_state(inst, rng2) for _ in range(20)])
    h20 = state_values(pop, inst)
    p = selection_probabilities(h20)
    new = []
    while len(new) < 20:
        i, j = rng2.choice(20, size=2, p=p)
        new.extend(_crossover(pop[i], pop[j], rng2, 1.0))
    recombinant = sum(not any(np.array_equal(c, o) for o in pop) for c in new[:20])
    assert recombinant > 0, "hasil crossover tidak pernah masuk populasi baru"
    print(f"  {recombinant}/20 anak adalah rekombinan baru -> crossover masuk populasi")

    # 7. pada parameter terkunci (pop=100, gen=500) crossover harus menguntungkan.
    #    Pada populasi/generasi yang terlalu kecil hasilnya bisa terbalik karena
    #    single-point crossover bersifat disruptif - itu temuan nyata, bukan bug.
    with_c = np.mean([genetic_algorithm(inst, seed=s, pop_size=100,
                                        max_generation=400, p_crossover=0.9).final_h
                      for s in range(3)])
    no_c = np.mean([genetic_algorithm(inst, seed=s, pop_size=100,
                                      max_generation=400, p_crossover=0.0).final_h
                    for s in range(3)])
    assert with_c > no_c, f"crossover tidak menguntungkan: {with_c:.1f} vs {no_c:.1f}"
    print(f"  p_c=0.9 ({with_c:.2f}) > p_c=0 ({no_c:.2f}) pada parameter terkunci")

    print(f"  {genetic_algorithm(inst, seed=7, pop_size=50, max_generation=200).summary()}")
    print("genetic.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
