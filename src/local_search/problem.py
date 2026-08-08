"""Penjadwalan Ujian Akhir Semester sebagai persoalan local search.

Konvensi yang dipegang seluruh paket ini, algoritma memaksimalkan state value
``h(x) <= 0`` dengan ``h = 0`` sebagai global maximum, jadi "lebih baik" selalu
berarti ``h_baru > h_lama``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

# Toleransi perbandingan h. Nilai h berorde 1e4..1e7 pada float64, sehingga
# 1e-9 jauh di atas galat pembulatan tetapi jauh di bawah beda nilai yang berarti.
EPS = 1e-9

#: Probabilitas memilih move M1 (reassign); sisanya M2 (swap). docs 01 §7.2
P_M1 = 0.7

State = np.ndarray  # shape (N,), dtype int32, gen g_e = t_e * R + r_e


# --------------------------------------------------------------------------- #
# Instance
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Instance:
    """Instance persoalan. docs 01 §2."""

    name: str
    n_days: int
    n_periods: int
    capacity: np.ndarray        # (R,) int
    is_lab: np.ndarray          # (R,) bool
    room_names: tuple[str, ...]
    enrol: np.ndarray           # (N,) int
    needs_lab: np.ndarray       # (N,) bool
    exam_codes: tuple[str, ...]
    conflict: np.ndarray        # (N, N) int, simetris, diagonal 0
    w_s1: float = 3.0
    w_s2: float = 1.0
    w_s3: float = 0.05
    reference_state: State | None = None
    reference_h: float | None = None

    # dihitung di __post_init__
    W_hard: float = field(init=False, default=0.0)
    gene_slot: np.ndarray = field(init=False, repr=False, default=None)
    gene_room: np.ndarray = field(init=False, repr=False, default=None)
    gene_day: np.ndarray = field(init=False, repr=False, default=None)
    gene_period: np.ndarray = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        set_ = lambda k, v: object.__setattr__(self, k, v)
        n_slots, n_rooms = self.n_days * self.n_periods, len(self.capacity)
        g = np.arange(n_slots * n_rooms)
        set_("gene_slot", g // n_rooms)
        set_("gene_room", g % n_rooms)
        set_("gene_day", (g // n_rooms) // self.n_periods)
        set_("gene_period", (g // n_rooms) % self.n_periods)

        # docs 01 §5.2 - W_hard dihitung dari instance, bukan konstanta, agar
        # satu pelanggaran hard SELALU lebih buruk daripada seluruh penalti soft.
        c_tot = float(self.conflict.sum()) / 2.0                     # sum_{i<j} C[i][j]
        w_max = float(np.maximum(0, self.capacity.max() - self.enrol).sum())
        set_("W_hard", 1.0 + (self.w_s1 + self.w_s2) * c_tot + self.w_s3 * w_max)

        self._validate()

    def _validate(self) -> None:
        c = self.conflict
        assert c.shape == (self.n_exams, self.n_exams), "conflict harus (N, N)"
        assert np.array_equal(c, c.T), "conflict harus simetris"
        assert not np.any(np.diag(c)), "diagonal conflict harus nol"
        assert self.n_exams <= self.n_genes, (
            f"instance tidak layak: N={self.n_exams} > |T|*R={self.n_genes}"
        )
        # N >= 2 diperlukan agar move M2 (swap) dan single-point crossover
        # terdefinisi; tanpa penjagaan ini numpy gagal jauh di dalam dengan pesan
        # "low >= high" yang tidak menjelaskan apa-apa.
        assert self.n_exams >= 2, (
            f"instance tidak layak: N={self.n_exams}, minimal 2 ujian "
            f"(swap dan crossover tidak terdefinisi untuk satu ujian)"
        )
        # setiap ujian harus punya minimal satu ruangan yang sah
        ok_room = (self.capacity[None, :] >= self.enrol[:, None]) & (
            ~self.needs_lab[:, None] | self.is_lab[None, :]
        )
        assert ok_room.any(axis=1).all(), "ada ujian tanpa ruangan yang memenuhi syarat"

    # -- properti turunan --------------------------------------------------- #
    @property
    def n_exams(self) -> int:
        return len(self.enrol)

    @property
    def n_rooms(self) -> int:
        return len(self.capacity)

    @property
    def n_slots(self) -> int:
        return self.n_days * self.n_periods

    @property
    def n_genes(self) -> int:
        return self.n_slots * self.n_rooms

    @property
    def search_space_log10(self) -> float:
        return self.n_exams * float(np.log10(self.n_genes))

    def describe(self) -> str:
        e = self.search_space_log10
        return (
            f"{self.name}: N={self.n_exams}, |T|={self.n_slots} "
            f"({self.n_days}d x {self.n_periods}p), R={self.n_rooms}, "
            f"ruang pencarian = {self.n_genes}^{self.n_exams} "
            f"~ {10 ** (e % 1):.2f}e{int(e)}, W_hard={self.W_hard:.1f}"
        )


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def random_state(inst: Instance, rng: np.random.Generator) -> State:
    """Initial state random seragam & independen per ujian. docs 01 §6."""
    return rng.integers(0, inst.n_genes, size=inst.n_exams, dtype=np.int32)


def decode(x: State, inst: Instance) -> tuple[np.ndarray, np.ndarray]:
    """Gen -> (timeslot, ruangan). docs 01 §3.2."""
    return x // inst.n_rooms, x % inst.n_rooms


def with_gene(x: State, e: int, g: int) -> State:
    y = x.copy()
    y[e] = g
    return y


# --------------------------------------------------------------------------- #
# State value h(x)
# --------------------------------------------------------------------------- #
def value_breakdown(x: State, inst: Instance) -> dict:
    """Rincian pelanggaran dan penalti. Versi naif O(N^2). docs 01 §4-§5."""
    n_rooms, n_per = inst.n_rooms, inst.n_periods
    t, r = x // n_rooms, x % n_rooms
    d, p = t // n_per, (t % n_per).astype(np.int64)

    n_h1 = int(np.count_nonzero(inst.enrol > inst.capacity[r]))
    n_h2 = int(np.count_nonzero(inst.needs_lab & ~inst.is_lab[r]))

    iu = np.triu_indices(inst.n_exams, 1)
    same_gene = x[:, None] == x[None, :]
    same_slot = t[:, None] == t[None, :]
    same_day = d[:, None] == d[None, :]
    adj_per = np.abs(p[:, None] - p[None, :]) == 1
    conf = inst.conflict

    n_h3 = float(same_gene[iu].sum())
    n_h4 = float((conf * same_slot)[iu].sum())
    n_s2 = float((conf * same_day)[iu].sum())
    n_s1 = float((conf * (same_day & adj_per))[iu].sum())
    n_s3 = float(np.maximum(0, inst.capacity[r] - inst.enrol).sum())

    hard = n_h1 + n_h2 + n_h3 + n_h4
    penalty = inst.W_hard * hard + inst.w_s1 * n_s1 + inst.w_s2 * n_s2 + inst.w_s3 * n_s3
    return {
        "H1_kapasitas": n_h1,
        "H2_tipe_ruangan": n_h2,
        "H3_bentrok_ruangan": n_h3,
        "H4_bentrok_mahasiswa": n_h4,
        "S1_berurutan": n_s1,
        "S2_dua_per_hari": n_s2,
        "S3_sisa_kursi": n_s3,
        "n_hard": hard,
        "penalty": penalty,
        "h": -penalty,
    }


def state_value(x: State, inst: Instance) -> float:
    """State value ``h(x) <= 0``; ``h = 0`` adalah global maximum. docs 01 §5.1."""
    return value_breakdown(x, inst)["h"]


def state_values(pop: np.ndarray, inst: Instance) -> np.ndarray:
    """``h`` untuk SELURUH populasi sekaligus. Hasilnya identik dengan memanggil
    :func:`state_value` satu per satu (dijamin oleh ``_selfcheck``).

    Genetic Algorithm mengevaluasi ``pop_size * max_generation`` state; loop Python
    atas :func:`state_value` menjadikannya penghambat utama.  Versi ini hanya
    menyusun pasangan segitiga atas ``N(N-1)/2`` sekali lalu menyiarkannya ke
    seluruh individu, sekitar 20x lebih cepat.
    """
    pop = np.atleast_2d(pop)
    n_rooms, n_per = inst.n_rooms, inst.n_periods
    t, r = pop // n_rooms, pop % n_rooms
    d, p = t // n_per, (t % n_per).astype(np.int64)

    n_h1 = (inst.enrol[None, :] > inst.capacity[r]).sum(1)
    n_h2 = (inst.needs_lab[None, :] & ~inst.is_lab[r]).sum(1)
    n_s3 = np.maximum(0, inst.capacity[r] - inst.enrol[None, :]).sum(1)

    a, b = np.triu_indices(inst.n_exams, 1)
    cw = inst.conflict[a, b].astype(np.float64)
    same_slot = t[:, a] == t[:, b]
    same_day = d[:, a] == d[:, b]
    n_h3 = (pop[:, a] == pop[:, b]).sum(1)
    n_h4 = (same_slot * cw).sum(1)
    n_s2 = (same_day * cw).sum(1)
    n_s1 = ((same_day & (np.abs(p[:, a] - p[:, b]) == 1)) * cw).sum(1)

    penalty = (inst.W_hard * (n_h1 + n_h2 + n_h3 + n_h4)
               + inst.w_s1 * n_s1 + inst.w_s2 * n_s2 + inst.w_s3 * n_s3)
    return -penalty


def is_feasible(x: State, inst: Instance) -> bool:
    """Seluruh hard constraint terpenuhi <=> ``h(x) > -W_hard``. docs 01 §5.2."""
    return state_value(x, inst) > -inst.W_hard


def violating_exams(x: State, inst: Instance) -> np.ndarray:
    """(N,) bool - ujian yang terlibat pelanggaran hard constraint (untuk render)."""
    t, r = x // inst.n_rooms, x % inst.n_rooms
    bad = (inst.enrol > inst.capacity[r]) | (inst.needs_lab & ~inst.is_lab[r])
    same_gene = x[:, None] == x[None, :]
    same_slot = t[:, None] == t[None, :]
    np.fill_diagonal(same_gene, False)
    np.fill_diagonal(same_slot, False)
    return bad | same_gene.any(1) | ((inst.conflict > 0) & same_slot).any(1)


# --------------------------------------------------------------------------- #
# Delta evaluation - docs 01 §5.4
# --------------------------------------------------------------------------- #
def contrib_all_genes(x: State, inst: Instance, e: int) -> np.ndarray:
    """Kontribusi penalti ujian ``e`` untuk SETIAP kemungkinan gen, ujian lain tetap.

    Mengembalikan array (n_genes,).  Biaya O(N + |T|*R), tervektorisasi - inilah
    yang membuat steepest-ascent (yang memindai seluruh successor tiap iterasi)
    layak dijalankan.  Suku yang tidak melibatkan ``e`` tidak dihitung karena
    nilainya sama untuk semua kandidat gen dan hilang saat pengurangan.
    """
    n_rooms, n_per = inst.n_rooms, inst.n_periods
    gr, gs, gd = inst.gene_room, inst.gene_slot, inst.gene_day

    # --- unary: hanya bergantung pada ruangan tujuan ---
    h1 = (inst.enrol[e] > inst.capacity[gr]).astype(np.float64)
    h2 = (inst.needs_lab[e] & ~inst.is_lab[gr]).astype(np.float64)
    s3 = np.maximum(0, inst.capacity[gr] - inst.enrol[e]).astype(np.float64)

    # --- H3 bentrok ruangan: banyaknya j != e dengan gen sama ---
    h3 = np.bincount(x, minlength=inst.n_genes).astype(np.float64)
    h3[x[e]] -= 1.0  # jangan hitung e terhadap dirinya sendiri

    # --- suku berbobot conflict.  C[e][e] = 0 sehingga j = e otomatis tidak
    #     menyumbang apa-apa dan tidak perlu dikecualikan. ---
    ce = inst.conflict[e].astype(np.float64)
    t_all = x // n_rooms
    slot_sum = np.bincount(t_all, weights=ce, minlength=inst.n_slots)  # (|T|,)

    h4 = slot_sum[gs]                       # bentrok mahasiswa: timeslot sama
    dp = slot_sum.reshape(inst.n_days, n_per)
    s2 = dp.sum(axis=1)[gd]                 # dua ujian dalam sehari
    left, right = np.zeros_like(dp), np.zeros_like(dp)
    left[:, 1:] = dp[:, :-1]
    right[:, :-1] = dp[:, 1:]
    s1 = (left + right).reshape(-1)[gs]     # periode berurutan (slot = day*P + period)

    return inst.W_hard * (h1 + h2 + h3 + h4) + inst.w_s1 * s1 + inst.w_s2 * s2 + inst.w_s3 * s3


def delta_h(x: State, inst: Instance, e: int, g_new: int) -> float:
    """Perubahan ``h`` akibat satu move M1. O(N + |T|*R). docs 01 §5.4."""
    c = contrib_all_genes(x, inst, e)
    return float(c[x[e]] - c[g_new])  # h = -penalty, jadi tandanya terbalik


# --------------------------------------------------------------------------- #
# Successor function & neighbor - docs 01 §7
# --------------------------------------------------------------------------- #
def successors_m1(x: State, inst: Instance) -> Iterator[tuple[int, int, float]]:
    """Successor function M1: SELURUH successor sebagai ``(e, g_baru, delta_h)``."""
    for e in range(inst.n_exams):
        c = contrib_all_genes(x, inst, e)
        base = c[x[e]]
        for g in range(inst.n_genes):
            if g != x[e]:
                yield e, g, float(base - c[g])


def best_neighbor(x: State, inst: Instance, rng: np.random.Generator) -> tuple[State, float]:
    """Neighbor = successor ber-``h`` tertinggi, **tie-break random**. docs 01 §7.3."""
    n_genes = inst.n_genes
    deltas = np.empty((inst.n_exams, n_genes), dtype=np.float64)
    for e in range(inst.n_exams):
        c = contrib_all_genes(x, inst, e)
        deltas[e] = c[x[e]] - c
        deltas[e, x[e]] = -np.inf  # successor wajib berbeda dari current state
    best = deltas.max()
    ties = np.flatnonzero(deltas.ravel() >= best - EPS)
    e, g = divmod(int(rng.choice(ties)), n_genes)
    return with_gene(x, e, g), float(deltas[e, g])


def random_neighbor(x: State, inst: Instance, rng: np.random.Generator) -> tuple[State, float]:
    """Neighbor = SATU successor random dari ``M1 u M2``. docs 01 §7.2."""
    if rng.random() < P_M1 or inst.n_exams < 2:
        return _random_m1(x, inst, rng)
    for _ in range(10):
        i, j = (int(v) for v in rng.choice(inst.n_exams, size=2, replace=False))
        if x[i] != x[j]:
            d1 = delta_h(x, inst, i, int(x[j]))
            y = with_gene(x, i, int(x[j]))
            d2 = delta_h(y, inst, j, int(x[i]))
            y[j] = x[i]
            return y, d1 + d2
    return _random_m1(x, inst, rng)  # populasi gen terlalu seragam untuk swap


def _random_m1(x: State, inst: Instance, rng: np.random.Generator) -> tuple[State, float]:
    e = int(rng.integers(inst.n_exams))
    g = int(rng.integers(inst.n_genes - 1))
    if g >= x[e]:
        g += 1  # sampling seragam pada {0..G-1} \ {x[e]}
    return with_gene(x, e, g), delta_h(x, inst, e, g)


# --------------------------------------------------------------------------- #
# Instance generator - docs 01 §8
# --------------------------------------------------------------------------- #
def generate_instance(
    seed: int,
    n_exams: int,
    n_days: int,
    n_periods: int,
    n_rooms: int,
    n_students: int,
    name: str = "synthetic",
    cap_min: int = 30,
    cap_max: int = 120,
    exams_per_student: tuple[int, int] = (4, 6),
    w_s1: float = 3.0,
    w_s2: float = 1.0,
    w_s3: float = 0.05,
) -> Instance:
    """Bangkitkan instance dari sebuah **solusi rujukan yang dijamin feasible**.

    Tanpa konstruksi ini sebuah instance random bisa saja tidak punya solusi
    feasible sama sekali, dan seluruh eksperimen akan terlihat seperti kegagalan
    algoritma padahal persoalannya memang mustahil.  docs 01 §8.
    """
    rng = np.random.default_rng(seed)
    n_slots, n_genes = n_days * n_periods, n_days * n_periods * n_rooms
    if n_exams > n_genes:
        raise ValueError(f"N={n_exams} melebihi |T|*R={n_genes}")

    capacity = rng.integers(cap_min, cap_max + 1, size=n_rooms)
    is_lab = np.zeros(n_rooms, dtype=bool)
    is_lab[rng.choice(n_rooms, size=max(1, n_rooms // 3), replace=False)] = True

    # 1. setiap ujian menempati (timeslot, ruangan) yang berbeda -> n_H3 = 0
    ref = rng.choice(n_genes, size=n_exams, replace=False).astype(np.int32)
    ref_t, ref_r = ref // n_rooms, ref % n_rooms

    # 2. peserta selalu muat di ruangan rujukannya -> n_H1 = 0
    lo = np.maximum(1, (capacity[ref_r] * 0.55).astype(int))
    enrol = np.array([rng.integers(lo[e], capacity[ref_r[e]] + 1) for e in range(n_exams)])

    # 3. hanya ujian di ruangan lab yang boleh menuntut lab -> n_H2 = 0
    needs_lab = is_lab[ref_r] & (rng.random(n_exams) < 0.8)

    # 4. setiap mahasiswa mengambil ujian pada timeslot yang berbeda -> n_H4 = 0
    exams_at: dict[int, list[int]] = {}
    for e, t in enumerate(ref_t):
        exams_at.setdefault(int(t), []).append(e)
    slots_used = sorted(exams_at)
    conflict = np.zeros((n_exams, n_exams), dtype=np.int64)
    k_lo, k_hi = exams_per_student
    for _ in range(n_students):
        k = min(int(rng.integers(k_lo, k_hi + 1)), len(slots_used))
        taken = [int(rng.choice(exams_at[int(s)]))
                 for s in rng.choice(slots_used, size=k, replace=False)]
        for a in range(k):
            for b in range(a + 1, k):
                conflict[taken[a], taken[b]] += 1
                conflict[taken[b], taken[a]] += 1

    inst = Instance(
        name=name,
        n_days=n_days,
        n_periods=n_periods,
        capacity=capacity,
        is_lab=is_lab,
        room_names=tuple(f"R{r}{'-lab' if is_lab[r] else ''}" for r in range(n_rooms)),
        enrol=enrol,
        needs_lab=needs_lab,
        exam_codes=tuple(f"MK{e:03d}" for e in range(n_exams)),
        conflict=conflict,
        w_s1=w_s1,
        w_s2=w_s2,
        w_s3=w_s3,
    )
    ref_h = state_value(ref, inst)
    if not is_feasible(ref, inst):
        raise AssertionError("generator bug: solusi rujukan tidak feasible")
    object.__setattr__(inst, "reference_state", ref)
    object.__setattr__(inst, "reference_h", ref_h)
    return inst


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def save_instance(inst: Instance, path: str | Path) -> None:
    """Tulis instance ke JSON sesuai skema docs 01 §2.1."""
    data = {
        "name": inst.name,
        "n_days": inst.n_days,
        "n_periods": inst.n_periods,
        "rooms": [
            {"id": r, "name": inst.room_names[r],
             "capacity": int(inst.capacity[r]), "is_lab": bool(inst.is_lab[r])}
            for r in range(inst.n_rooms)
        ],
        "exams": [
            {"id": e, "code": inst.exam_codes[e],
             "enrol": int(inst.enrol[e]), "needs_lab": bool(inst.needs_lab[e])}
            for e in range(inst.n_exams)
        ],
        "conflict": inst.conflict.tolist(),
        "weights": {"w_s1": inst.w_s1, "w_s2": inst.w_s2, "w_s3": inst.w_s3},
    }
    if inst.reference_state is not None:
        data["reference_solution"] = {
            "genes": [int(v) for v in inst.reference_state],
            "h": float(inst.reference_h),
        }
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_instance(path: str | Path) -> Instance:
    """Baca instance dari JSON, validasi prasyarat, hitung ``W_hard``."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rooms, exams, w = d["rooms"], d["exams"], d.get("weights", {})
    inst = Instance(
        name=d.get("name", Path(path).stem),
        n_days=d["n_days"],
        n_periods=d["n_periods"],
        capacity=np.array([r["capacity"] for r in rooms]),
        is_lab=np.array([bool(r["is_lab"]) for r in rooms]),
        room_names=tuple(r.get("name", f"R{i}") for i, r in enumerate(rooms)),
        enrol=np.array([e["enrol"] for e in exams]),
        needs_lab=np.array([bool(e["needs_lab"]) for e in exams]),
        exam_codes=tuple(e.get("code", f"MK{i}") for i, e in enumerate(exams)),
        conflict=np.array(d["conflict"], dtype=np.int64),
        w_s1=float(w.get("w_s1", 3.0)),
        w_s2=float(w.get("w_s2", 1.0)),
        w_s3=float(w.get("w_s3", 0.05)),
    )
    if "reference_solution" in d:
        ref = np.array(d["reference_solution"]["genes"], dtype=np.int32)
        object.__setattr__(inst, "reference_state", ref)
        object.__setattr__(inst, "reference_h", float(d["reference_solution"]["h"]))
    return inst


# --------------------------------------------------------------------------- #
# Self-check - docs 01 §5.4 mewajibkan ini
# --------------------------------------------------------------------------- #
def _selfcheck(verbose: bool = True) -> None:
    def say(msg):
        if verbose:
            print(f"  {msg}")

    rng = np.random.default_rng(0)
    inst = generate_instance(seed=1, n_exams=12, n_days=3, n_periods=2,
                             n_rooms=3, n_students=60, name="selfcheck")

    # 1. delta_h harus persis sama dengan menghitung ulang h dari nol
    worst = 0.0
    for _ in range(500):
        x = random_state(inst, rng)
        e = int(rng.integers(inst.n_exams))
        g = int(rng.integers(inst.n_genes))
        expected = state_value(with_gene(x, e, g), inst) - state_value(x, inst)
        worst = max(worst, abs(delta_h(inst=inst, x=x, e=e, g_new=g) - expected))
    assert worst < 1e-6, f"delta_h menyimpang hingga {worst}"
    say(f"delta_h == recompute penuh (galat maks {worst:.2e}, 500 kasus)")

    # 2. delta yang dikembalikan random_neighbor (termasuk swap M2) harus benar
    worst = 0.0
    for _ in range(500):
        x = random_state(inst, rng)
        y, d = random_neighbor(x, inst, rng)
        assert not np.array_equal(x, y), "neighbor wajib berbeda dari current state"
        worst = max(worst, abs((state_value(y, inst) - state_value(x, inst)) - d))
    assert worst < 1e-6, f"delta random_neighbor menyimpang hingga {worst}"
    say(f"delta random_neighbor (M1+M2) benar (galat maks {worst:.2e}, 500 kasus)")

    # 3. best_neighbor harus benar-benar successor terbaik menurut enumerasi penuh
    for _ in range(20):
        x = random_state(inst, rng)
        brute = max(d for _, _, d in successors_m1(x, inst))
        _, d = best_neighbor(x, inst, rng)
        assert abs(brute - d) < 1e-6, f"best_neighbor {d} != enumerasi penuh {brute}"
    say("best_neighbor == maksimum enumerasi penuh successor (20 kasus)")

    # 4. tie-break wajib random, bukan "yang pertama ditemukan" (docs 01 §7.3)
    x = np.zeros(inst.n_exams, dtype=np.int32)  # banyak nilai h kembar
    picks = {tuple(best_neighbor(x, inst, np.random.default_rng(s))[0]) for s in range(30)}
    assert len(picks) > 1, "tie-break tidak random"
    say(f"tie-break random terverifikasi ({len(picks)} hasil berbeda dari 30 seed)")

    # 5. solusi rujukan wajib feasible, dan definisi feasible harus konsisten
    assert is_feasible(inst.reference_state, inst), "solusi rujukan tidak feasible"
    for _ in range(200):
        x = random_state(inst, rng)
        br = value_breakdown(x, inst)
        assert is_feasible(x, inst) == (br["n_hard"] == 0), "is_feasible tidak konsisten"
    say("solusi rujukan feasible; h > -W_hard <=> nol pelanggaran hard (200 kasus)")

    # 6. versi tervektorisasi WAJIB identik dengan state_value satu per satu
    pop = np.stack([random_state(inst, rng) for _ in range(200)])
    worst = float(np.abs(state_values(pop, inst)
                         - [state_value(i, inst) for i in pop]).max())
    assert worst < 1e-6, f"state_values menyimpang hingga {worst}"
    say(f"state_values == state_value per individu (galat maks {worst:.2e}, 200 individu)")

    # 7. round-trip JSON tidak boleh mengubah nilai apa pun
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.json"
        save_instance(inst, p)
        back = load_instance(p)
        x = random_state(inst, rng)
        assert abs(state_value(x, inst) - state_value(x, back)) < 1e-9
        assert abs(inst.W_hard - back.W_hard) < 1e-9
        assert np.array_equal(inst.reference_state, back.reference_state)
    say("round-trip JSON menjaga h dan W_hard")

    print("problem.py selfcheck OK")


if __name__ == "__main__":
    _selfcheck()
