#!/usr/bin/env python3
"""Mesure le coefficient de pression autour d'un bord de fuite dans un VTK PDE."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence


Point = tuple[float, float]


@dataclass(frozen=True)
class TrailingEdgeTarget:
    """Sommet de bord de fuite demandé et nœud de maillage associé."""

    label: str
    requested_position: Point
    node: int
    position: Point
    match_distance: float


@dataclass(frozen=True)
class RegionMetrics:
    """Mesures sur l'union des cellules associées à un ou plusieurs sommets."""

    incident_cells: tuple[int, ...]
    downstream_cells: tuple[int, ...]
    incident_area: float
    downstream_extent: float
    incident_minimum: float
    incident_mean: float
    incident_maximum: float
    downstream_mean: float
    downstream_maximum: float


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse quantitative locale du bord de fuite dans un VTK legacy ASCII."
    )
    parser.add_argument("vtk", type=Path)
    parser.add_argument(
        "--te-x",
        type=float,
        help="abscisse du sommet unique (interface historique)",
    )
    parser.add_argument(
        "--te-y",
        type=float,
        help="ordonnée du sommet unique (interface historique)",
    )
    parser.add_argument(
        "--te-upper",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="coordonnées du sommet supérieur d'un bord de fuite fini",
    )
    parser.add_argument(
        "--te-lower",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="coordonnées du sommet inférieur d'un bord de fuite fini",
    )
    parser.add_argument("--reference-pressure", type=float, default=101325.0)
    parser.add_argument("--reference-density", type=float, default=1.225)
    parser.add_argument("--reference-mach", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=1.4)
    parser.add_argument("--downstream-min", type=float, default=0.02)
    parser.add_argument("--downstream-max", type=float, default=0.05)
    parser.add_argument("--half-height", type=float, default=0.02)
    parsed = parser.parse_args(arguments)

    legacy_count = sum(value is not None for value in (parsed.te_x, parsed.te_y))
    finite_count = sum(value is not None for value in (parsed.te_upper, parsed.te_lower))
    if legacy_count != 0 and finite_count != 0:
        parser.error("utilisez soit --te-x/--te-y, soit --te-upper/--te-lower")
    if legacy_count == 1:
        parser.error("--te-x et --te-y doivent être fournis ensemble")
    if finite_count == 1:
        parser.error("--te-upper et --te-lower doivent être fournis ensemble")
    if legacy_count == 0 and finite_count == 0:
        parser.error("indiquez --te-x/--te-y ou --te-upper/--te-lower")
    if not parsed.downstream_max > parsed.downstream_min >= 0.0:
        parser.error("la fenêtre aval doit vérifier 0 <= min < max")
    if not parsed.half_height > 0.0:
        parser.error("--half-height doit être strictement positif")
    return parsed


def find_line(lines: list[str], prefix: str) -> int:
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            return index
    raise ValueError(f"section VTK absente : {prefix}")


def read_mesh(lines: list[str]) -> tuple[list[Point], list[list[int]]]:
    point_line = find_line(lines, "POINTS ")
    point_count = int(lines[point_line].split()[1])
    points = [
        (float(values[0]), float(values[1]))
        for values in (lines[point_line + 1 + offset].split() for offset in range(point_count))
    ]

    cell_line = find_line(lines, "CELLS ")
    cell_count = int(lines[cell_line].split()[1])
    cells: list[list[int]] = []
    for offset in range(cell_count):
        values = [int(value) for value in lines[cell_line + 1 + offset].split()]
        if values[0] != len(values) - 1:
            raise ValueError("connectivité VTK incohérente")
        cells.append(values[1:])
    return points, cells


def read_scalar(lines: list[str], name: str, count: int) -> list[float] | None:
    try:
        scalar_line = find_line(lines, f"SCALARS {name} ")
    except ValueError:
        return None
    if lines[scalar_line + 1] != "LOOKUP_TABLE default":
        raise ValueError(f"table VTK inattendue pour {name}")
    return [float(lines[scalar_line + 2 + offset]) for offset in range(count)]


def cell_center(points: list[Point], cell: list[int]) -> Point:
    inverse_count = 1.0 / len(cell)
    return (
        sum(points[node][0] for node in cell) * inverse_count,
        sum(points[node][1] for node in cell) * inverse_count,
    )


def cell_area(points: list[Point], cell: list[int]) -> float:
    twice_area = 0.0
    for local, first_node in enumerate(cell):
        second_node = cell[(local + 1) % len(cell)]
        first = points[first_node]
        second = points[second_node]
        twice_area += first[0] * second[1] - first[1] * second[0]
    return 0.5 * abs(twice_area)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def match_target(points: list[Point], label: str, requested_position: Point) -> TrailingEdgeTarget:
    if not points:
        raise ValueError("le VTK ne contient aucun nœud")
    node = min(
        range(len(points)),
        key=lambda candidate: (
            (points[candidate][0] - requested_position[0]) ** 2
            + (points[candidate][1] - requested_position[1]) ** 2
        ),
    )
    position = points[node]
    return TrailingEdgeTarget(
        label=label,
        requested_position=requested_position,
        node=node,
        position=position,
        match_distance=math.hypot(
            position[0] - requested_position[0],
            position[1] - requested_position[1],
        ),
    )


def match_targets(arguments: argparse.Namespace, points: list[Point]) -> list[TrailingEdgeTarget]:
    if arguments.te_x is not None:
        return [match_target(points, "unique", (arguments.te_x, arguments.te_y))]

    targets = [
        match_target(points, "supérieur", tuple(arguments.te_upper)),
        match_target(points, "inférieur", tuple(arguments.te_lower)),
    ]
    if targets[0].node == targets[1].node:
        raise ValueError(
            "les deux extrémités demandées correspondent au même nœud ; "
            "utilisez --te-x/--te-y pour une cuspide unique"
        )
    return targets


def incident_cells(cells: list[list[int]], target: TrailingEdgeTarget) -> tuple[int, ...]:
    selected = tuple(cell for cell, nodes in enumerate(cells) if target.node in nodes)
    if not selected:
        raise ValueError(f"aucune cellule incidente au nœud de bord de fuite {target.label}")
    return selected


def compute_region_metrics(
    points: list[Point],
    cells: list[list[int]],
    centers: list[Point],
    coefficients: list[float],
    targets: list[TrailingEdgeTarget],
    downstream_minimum: float,
    downstream_maximum: float,
    half_height: float,
) -> RegionMetrics:
    incident_by_target = [(target, incident_cells(cells, target)) for target in targets]
    incident = tuple(
        sorted({cell for _, target_cells in incident_by_target for cell in target_cells})
    )
    downstream = tuple(
        cell
        for cell, center in enumerate(centers)
        if any(
            downstream_minimum <= center[0] - target.position[0] <= downstream_maximum
            and abs(center[1] - target.position[1]) <= half_height
            for target in targets
        )
    )
    if not downstream:
        labels = "/".join(target.label for target in targets)
        raise ValueError(f"fenêtre aval {labels} vide ; adaptez ses dimensions")

    incident_values = [coefficients[cell] for cell in incident]
    downstream_values = [coefficients[cell] for cell in downstream]
    downstream_extent = max(
        points[node][0] - target.position[0]
        for target, target_cells in incident_by_target
        for cell in target_cells
        for node in cells[cell]
    )
    return RegionMetrics(
        incident_cells=incident,
        downstream_cells=downstream,
        incident_area=sum(cell_area(points, cells[cell]) for cell in incident),
        downstream_extent=downstream_extent,
        incident_minimum=min(incident_values),
        incident_mean=sum(incident_values) / len(incident_values),
        incident_maximum=max(incident_values),
        downstream_mean=sum(downstream_values) / len(downstream_values),
        downstream_maximum=max(downstream_values),
    )


def print_metrics(metrics: RegionMetrics, indent: str = "") -> None:
    print(f"{indent}cellules incidentes     : {len(metrics.incident_cells)}")
    print(f"{indent}aire incidente          : {metrics.incident_area:.9e}")
    print(f"{indent}extension aval incidente: {metrics.downstream_extent:.9e}")
    print(
        f"{indent}Cp incident min/moy/max: "
        f"{metrics.incident_minimum:.9e} / "
        f"{metrics.incident_mean:.9e} / "
        f"{metrics.incident_maximum:.9e}"
    )
    print(
        f"{indent}Cp fenêtre aval moy/max: "
        f"{metrics.downstream_mean:.9e} / "
        f"{metrics.downstream_maximum:.9e} "
        f"({len(metrics.downstream_cells)} cellules)"
    )


def load_pressure_coefficients(
    lines: list[str], cell_count: int, arguments: argparse.Namespace
) -> tuple[list[float], str]:
    coefficients = read_scalar(lines, "pressure_coefficient", cell_count)
    if coefficients is not None:
        return coefficients, "pressure_coefficient exporté"

    pressures = read_scalar(lines, "pressure", cell_count)
    if pressures is None:
        raise ValueError("le VTK ne contient ni pressure_coefficient ni pressure")
    sound_speed = math.sqrt(
        arguments.gamma * arguments.reference_pressure / arguments.reference_density
    )
    reference_speed = arguments.reference_mach * sound_speed
    dynamic_pressure = 0.5 * arguments.reference_density * reference_speed * reference_speed
    if not dynamic_pressure > 0.0:
        raise ValueError("pression dynamique de référence non positive")
    return (
        [
            (pressure - arguments.reference_pressure) / dynamic_pressure
            for pressure in pressures
        ],
        "Cp recalculé depuis pressure",
    )


def main(command_line: Sequence[str] | None = None) -> None:
    arguments = parse_arguments(command_line)
    lines = arguments.vtk.read_text(encoding="utf-8").splitlines()
    points, cells = read_mesh(lines)
    coefficients, coefficient_source = load_pressure_coefficients(
        lines, len(cells), arguments
    )
    centers = [cell_center(points, cell) for cell in cells]
    targets = match_targets(arguments, points)

    print(f"fichier                 : {arguments.vtk}")
    print(f"source Cp               : {coefficient_source}")
    if len(targets) == 1:
        target = targets[0]
        metrics = compute_region_metrics(
            points,
            cells,
            centers,
            coefficients,
            targets,
            arguments.downstream_min,
            arguments.downstream_max,
            arguments.half_height,
        )
        print(f"nœud de fuite           : {target.node} @ {target.position}")
        print(f"écart à la coordonnée   : {target.match_distance:.9e}")
        print_metrics(metrics)
    else:
        individual_metrics = []
        for target in targets:
            metrics = compute_region_metrics(
                points,
                cells,
                centers,
                coefficients,
                [target],
                arguments.downstream_min,
                arguments.downstream_max,
                arguments.half_height,
            )
            individual_metrics.append(metrics)
            print(f"bord de fuite {target.label}:")
            print(f"  nœud                    : {target.node} @ {target.position}")
            print(f"  écart à la coordonnée   : {target.match_distance:.9e}")
            print_metrics(metrics, "  ")

        combined = compute_region_metrics(
            points,
            cells,
            centers,
            coefficients,
            targets,
            arguments.downstream_min,
            arguments.downstream_max,
            arguments.half_height,
        )
        shared = set(individual_metrics[0].incident_cells).intersection(
            individual_metrics[1].incident_cells
        )
        print("bord de fuite ensemble (union sans double comptage):")
        print(f"  cellules partagées      : {len(shared)}")
        print_metrics(combined, "  ")

    print(
        "Cp global p02/p50/p98  : "
        f"{percentile(coefficients, 0.02):.9e} / "
        f"{percentile(coefficients, 0.50):.9e} / "
        f"{percentile(coefficients, 0.98):.9e}"
    )


if __name__ == "__main__":
    main()
