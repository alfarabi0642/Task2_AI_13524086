"""Tipe hasil bersama seluruh algoritma. docs 01 §10."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .problem import Instance, State, is_feasible, state_value


@dataclass
class SearchResult:
    algorithm: str
    initial_state: State
    final_state: State
    initial_h: float
    final_h: float
    history: list[float]        # h per iterasi -> bahan plot
    n_iterations: int
    duration_sec: float
    is_feasible: bool
    reference_h: float | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def build(cls, algorithm, inst: Instance, x0, xf, history, n_iterations,
              duration_sec, **extra) -> "SearchResult":
        """Hitung ulang h final dari nol supaya nilai yang dilaporkan tidak
        bergantung pada akumulasi delta sepanjang ribuan iterasi."""
        hf = state_value(xf, inst)
        if history:
            assert abs(history[-1] - hf) < 1e-6, (
                f"{algorithm}: h akhir dari akumulasi delta ({history[-1]}) "
                f"menyimpang dari hasil hitung ulang ({hf})"
            )
        return cls(
            algorithm=algorithm,
            initial_state=np.asarray(x0).copy(),
            final_state=np.asarray(xf).copy(),
            initial_h=state_value(x0, inst),
            final_h=hf,
            history=list(history),
            n_iterations=n_iterations,
            duration_sec=duration_sec,
            is_feasible=is_feasible(xf, inst),
            reference_h=inst.reference_h,
            extra=extra,
        )

    @property
    def gap_to_reference(self) -> float | None:
        """Rasio h akhir terhadap h solusi rujukan; >1 berarti mengungguli rujukan."""
        if self.reference_h is None or self.reference_h == 0:
            return None
        return self.reference_h / self.final_h if self.final_h != 0 else float("inf")

    def summary(self) -> str:
        ref = "" if self.reference_h is None else f" | h* = {self.reference_h:12.2f}"
        return (
            f"{self.algorithm:<28} h: {self.initial_h:14.2f} -> {self.final_h:12.2f}"
            f"{ref} | feasible: {'YA ' if self.is_feasible else 'TIDAK'}"
            f" | {self.n_iterations:6d} iter | {self.duration_sec:7.2f}s"
        )
