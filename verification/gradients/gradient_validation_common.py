"""Outils communs aux campagnes indépendantes de validation des gradients."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Iterable, Mapping

import numpy as np


TWO_PI = 2.0 * np.pi


def smooth_periodic_field(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retourne une fonction périodique lisse et son gradient analytique."""
    x = points[:, 0]
    y = points[:, 1]
    phase = TWO_PI * (x + 2.0 * y)
    phase_2 = TWO_PI * (2.0 * x - y)

    values = (
        np.sin(TWO_PI * x)
        + 0.35 * np.cos(TWO_PI * y)
        + 0.20 * np.sin(phase)
        + 0.10 * np.cos(phase_2)
    )
    gradient = np.column_stack(
        (
            TWO_PI * np.cos(TWO_PI * x)
            + 0.20 * TWO_PI * np.cos(phase)
            - 0.20 * TWO_PI * np.sin(phase_2),
            -0.35 * TWO_PI * np.sin(TWO_PI * y)
            + 0.40 * TWO_PI * np.cos(phase)
            + 0.10 * TWO_PI * np.sin(phase_2),
        )
    )
    return values, gradient


@dataclass
class ErrorAccumulator:
    """Agrège les normes et le conditionnement sur plusieurs réalisations."""

    absolute_sum: float = 0.0
    square_sum: float = 0.0
    maximum: float = 0.0
    count: int = 0
    conditions: list[np.ndarray] = field(default_factory=list)

    def add(self, error: np.ndarray, condition: np.ndarray) -> None:
        self.absolute_sum += float(np.sum(error))
        self.square_sum += float(np.sum(error * error))
        self.maximum = max(self.maximum, float(np.max(error)))
        self.count += error.size
        self.conditions.append(condition)

    def finish(self) -> dict[str, float]:
        if self.count == 0 or not self.conditions:
            raise RuntimeError("aucune erreur n'a été accumulée")
        condition = np.concatenate(self.conditions)
        return {
            "l1": self.absolute_sum / self.count,
            "l2": np.sqrt(self.square_sum / self.count),
            "linf": self.maximum,
            "cond50": float(np.quantile(condition, 0.50)),
            "cond99": float(np.quantile(condition, 0.99)),
            "condmax": float(np.max(condition)),
        }


def parse_csv_ints(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item]


def parse_csv_floats(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item]


def convergence_order(
    h: Iterable[float], error: Iterable[float], tail: int = 4
) -> float:
    h_array = np.asarray(list(h), dtype=float)
    error_array = np.asarray(list(error), dtype=float)
    use = min(tail, h_array.size)
    if use < 2:
        return float("nan")
    return float(
        np.polyfit(np.log(h_array[-use:]), np.log(error_array[-use:]), 1)[0]
    )


def print_results(
    results: Mapping[Hashable, list[dict[str, float]]],
    *,
    title: str | None = None,
) -> None:
    """Affiche les normes, ordres locaux et pente ajustée finale."""
    if title is not None:
        print(f"\n## {title}")

    for name, rows in results.items():
        print(f"\n{name}")
        print(
            " n       L1            L2            Linf          pL2    "
            "cond50 cond99 condmax"
        )
        previous = None
        for row in rows:
            local_order = float("nan")
            if previous is not None:
                local_order = np.log(previous["l2"] / row["l2"]) / np.log(
                    previous["h"] / row["h"]
                )
            print(
                f"{int(row['n']):3d}  {row['l1']:12.5e}  {row['l2']:12.5e}  "
                f"{row['linf']:12.5e}  {local_order:5.2f}  "
                f"{row['cond50']:6.2f} {row['cond99']:6.2f} "
                f"{row['condmax']:7.2f}"
            )
            previous = row

        h = [row["h"] for row in rows]
        orders = {
            norm: convergence_order(h, [row[norm] for row in rows])
            for norm in ("l1", "l2", "linf")
        }
        print(
            "ordre ajusté (4 derniers niveaux): "
            f"L1={orders['l1']:.3f}, L2={orders['l2']:.3f}, "
            f"Linf={orders['linf']:.3f}"
        )
