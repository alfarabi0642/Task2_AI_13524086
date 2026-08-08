"""Visualisasi teks dan grafik. docs 01 §10.

Spesifikasi tugas mewajibkan PoC menampilkan state awal, state akhir, dan nilai
objective function selama proses pencarian - minimal dalam bentuk teks.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .problem import Instance, State, decode, value_breakdown, violating_exams
from .result import SearchResult

_LABELS = {
    "H1_kapasitas": ("H1 kapasitas ruangan", "hard"),
    "H2_tipe_ruangan": ("H2 tipe ruangan", "hard"),
    "H3_bentrok_ruangan": ("H3 bentrok ruangan", "hard"),
    "H4_bentrok_mahasiswa": ("H4 bentrok mahasiswa", "hard"),
    "S1_berurutan": ("S1 ujian berurutan", "s1"),
    "S2_dua_per_hari": ("S2 dua ujian sehari", "s2"),
    "S3_sisa_kursi": ("S3 sisa kursi terbuang", "s3"),
}


# --------------------------------------------------------------------------- #
# Teks
# --------------------------------------------------------------------------- #
def render_state(x: State, inst: Instance, cell_width: int = 20) -> str:
    """Grid hari x periode x ruangan; ujian yang melanggar hard constraint diberi [!]."""
    t, r = decode(x, inst)
    bad = violating_exams(x, inst)
    cells: dict[tuple[int, int, int], list[str]] = {}
    for e in range(inst.n_exams):
        key = (int(t[e]) // inst.n_periods, int(t[e]) % inst.n_periods, int(r[e]))
        cells.setdefault(key, []).append(inst.exam_codes[e] + ("[!]" if bad[e] else ""))

    rw = max(len(n) for n in inst.room_names)
    pad = 4 + rw + 2
    lines = [" " * pad + "".join(f"Periode {p + 1}".ljust(cell_width)
                                 for p in range(inst.n_periods))]
    for d in range(inst.n_days):
        for i, room in enumerate(inst.room_names):
            row = (f"H{d + 1}  " if i == 0 else "    ") + room.ljust(rw) + "| "
            for p in range(inst.n_periods):
                got = cells.get((d, p, i), [])
                row += (" + ".join(got) if got else "-").ljust(cell_width)
            lines.append(row.rstrip())
        if d < inst.n_days - 1:
            lines.append("")
    lines.append("[!] = ujian terlibat pelanggaran hard constraint")
    return "\n".join(lines)


def render_breakdown(x: State, inst: Instance) -> str:
    b = value_breakdown(x, inst)
    w = {"hard": inst.W_hard, "s1": inst.w_s1, "s2": inst.w_s2, "s3": inst.w_s3}
    out = [f"--- RINCIAN PENALTI ---   (W_hard = {inst.W_hard:.1f}, dihitung dari instance)"]
    for key, (label, kind) in _LABELS.items():
        n = b[key]
        out.append(f"{label:<24}: {n:>10.0f}  x {w[kind]:>9.2f} = {n * w[kind]:>14.2f}")
    out.append("-" * 66)
    out.append(f"{'TOTAL penalti':<24}: {'':>10}    {'':>9}   {b['penalty']:>14.2f}")
    out.append(f"{'h = -(penalti)':<24}: {'':>10}    {'':>9}   {b['h']:>14.2f}")
    feas = b["n_hard"] == 0
    out.append(f"{'feasible':<24}: {'YA' if feas else 'TIDAK'}"
               f"   (feasible <=> h > {-inst.W_hard:.1f})")
    if inst.reference_h is not None:
        out.append(f"{'h* solusi rujukan':<24}: {inst.reference_h:>14.2f}"
                   f"   ({'mengungguli' if b['h'] > inst.reference_h else 'di bawah'} rujukan)")
    return "\n".join(out)


def render_progress(res: SearchResult, n_lines: int = 10) -> str:
    """Nilai objective function selama proses pencarian, dicuplik dari history."""
    hist = res.history
    if len(hist) < 2:
        return "(pencarian berhenti pada iterasi pertama)"
    step = max(1, (len(hist) - 1) // n_lines)
    idx = list(range(0, len(hist), step))
    if idx[-1] != len(hist) - 1:
        idx.append(len(hist) - 1)

    t0, alpha = res.extra.get("T0"), res.extra.get("alpha")
    unit = "generasi" if res.algorithm.startswith("Genetic") else "iterasi"
    out = ["--- PROGRES OBJECTIVE FUNCTION ---"]
    for i in idx:
        line = f"{unit} {i:>7} | h = {hist[i]:>14.2f}"
        if t0 is not None and alpha:
            line += f" | T = {t0 * alpha ** i:>12.4f}"
        out.append(line)
    return "\n".join(out)


def render_extra(res: SearchResult) -> str:
    skip = {"accept_prob_history", "best_history", "avg_history", "seed"}
    items = [(k, v) for k, v in res.extra.items() if k not in skip]
    if not items:
        return ""
    out = ["--- METRIK KHAS ALGORITMA ---"]
    for k, v in items:
        out.append(f"{k:<24}: {np.round(v, 4) if isinstance(v, float) else v}")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Grafik
# --------------------------------------------------------------------------- #
def _axes(figsize=(9, 5)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt, plt.subplots(figsize=figsize)


def plot_history(results: list[SearchResult], path: str | Path,
                 title: str = "Objective function terhadap iterasi") -> Path:
    """Kurva ``h`` terhadap iterasi.

    Sumbu-x log karena panjang run berbeda tiga orde besaran (steepest-ascent ~10
    iterasi, SA ~40.000); sumbu-y symlog karena ``h`` bergerak dari ~-1e5 ke ~-1e2.
    """
    plt, (fig, ax) = _axes()
    for r in results:
        ax.plot(np.arange(1, len(r.history) + 1), r.history, lw=1.2, label=r.algorithm)
    ref = next((r.reference_h for r in results if r.reference_h is not None), None)
    if ref is not None:
        ax.axhline(ref, ls="--", lw=1, color="grey", label=f"solusi rujukan h* = {ref:.0f}")
    ax.set_xscale("log")
    ax.set_yscale("symlog")
    ax.set_ylim(top=0)  # h <= 0 selalu; tanpa ini separuh sumbu terbuang
    ax.set_xlabel("iterasi (skala log)")
    ax.set_ylabel("state value h  (skala symlog, makin tinggi makin baik)")
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def plot_sa_acceptance(res: SearchResult, path: str | Path) -> Path:
    """Move probability ``e^(dE/T)`` terhadap iterasi - meluruh seiring pendinginan."""
    probs = res.extra.get("accept_prob_history", [])
    plt, (fig, ax) = _axes()
    ax.plot(np.arange(len(probs)), probs, lw=.4, alpha=.5, color="tab:blue")
    if len(probs) > 200:  # rerata bergerak agar tren terlihat di balik derau
        k = len(probs) // 100
        ma = np.convolve(probs, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(ma)), ma, lw=1.8, color="tab:red", label=f"rerata bergerak ({k})")
        ax.legend(fontsize=8)
    ax.set_xlabel("iterasi (hanya move yang memburuk)")
    ax.set_ylabel(r"move probability  $e^{\Delta E / T}$")
    ax.set_title(f"Simulated Annealing - peluang menerima move memburuk\n"
                 f"T0 = {res.extra.get('T0', 0):.1f}, alpha = {res.extra.get('alpha')}, "
                 f"stuck_count = {res.extra.get('stuck_count')}")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def plot_ga_fitness(res: SearchResult, path: str | Path) -> Path:
    """Best dan average fitness populasi per generasi (diwajibkan skema eksperimen)."""
    best, avg = res.extra.get("best_history", []), res.extra.get("avg_history", [])
    plt, (fig, ax) = _axes()
    g = np.arange(1, len(best) + 1)
    ax.plot(g, best, lw=1.5, label="best h populasi")
    ax.plot(g, avg, lw=1.2, ls="--", label="rata-rata h populasi")
    if res.reference_h is not None:
        ax.axhline(res.reference_h, ls=":", lw=1, color="grey",
                   label=f"solusi rujukan h* = {res.reference_h:.0f}")
    ax.set_yscale("symlog")
    ax.set_ylim(top=0)
    ax.set_xlabel("generasi")
    ax.set_ylabel("state value h (symlog)")
    ax.set_title(f"Genetic Algorithm - pop_size = {res.extra.get('pop_size')}, "
                 f"{res.extra.get('n_generations')} generasi")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def save_history_csv(res: SearchResult, path: str | Path) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "h"])
        w.writerows(enumerate(res.history))
    return Path(path)
