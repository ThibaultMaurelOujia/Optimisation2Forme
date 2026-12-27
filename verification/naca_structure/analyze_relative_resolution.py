#!/usr/bin/env python3
"""Compare quantitativement les résolutions fluide et structure de deux niveaux."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from validate_solid_interface import (
    Mesh,
    conformal_interface_metrics,
    named_line_elements,
    read_mesh,
    require_closed_partition,
)


@dataclass(frozen=True)
class LevelMetrics:
    fluid_cell_count: int
    solid_cell_count: int
    interface_edge_count: int
    tangential_sizes: tuple[float, ...]
    fluid_wall_sizes: tuple[float, ...]
    solid_skin_sizes: tuple[float, ...]
    solid_characteristic_sizes: tuple[float, ...]


def polygon_area(mesh: Mesh, nodes: tuple[int, ...]) -> float:
    twice_area = 0.0
    for index, node in enumerate(nodes):
        next_node = nodes[(index + 1) % len(nodes)]
        x, y = mesh.nodes[node]
        next_x, next_y = mesh.nodes[next_node]
        twice_area += x * next_y - y * next_x
    area = 0.5 * abs(twice_area)
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError("cellule dégénérée pendant l'audit de résolution")
    return area


def quantile(values: tuple[float, ...], probability: float) -> float:
    if not values:
        raise ValueError("échantillon vide pendant l'audit de résolution")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return (1.0 - weight) * ordered[lower] + weight * ordered[upper]


def cell_edge_size_map(mesh: Mesh) -> dict[tuple[int, int], list[float]]:
    result: dict[tuple[int, int], list[float]] = {}
    cell_nodes = [
        (node_a, node_b, node_c)
        for _, node_a, node_b, node_c in mesh.triangles
    ]
    cell_nodes.extend(
        (node_a, node_b, node_c, node_d)
        for _, node_a, node_b, node_c, node_d in mesh.quadrilaterals
    )
    for nodes in cell_nodes:
        area = polygon_area(mesh, nodes)
        for index, node in enumerate(nodes):
            next_node = nodes[(index + 1) % len(nodes)]
            edge = tuple(sorted((node, next_node)))
            edge_length = math.dist(mesh.nodes[node], mesh.nodes[next_node])
            if edge_length <= 0.0:
                raise ValueError("arête de longueur nulle pendant l'audit de résolution")
            # A/l est la hauteur moyenne normale pour un quadrilatère ; pour
            # un triangle, la hauteur géométrique vaut 2A/l.
            multiplier = 2.0 if len(nodes) == 3 else 1.0
            result.setdefault(edge, []).append(multiplier * area / edge_length)
    return result


def metrics_for_level(fluid_path: Path, solid_path: Path) -> LevelMetrics:
    fluid = read_mesh(fluid_path)
    solid = read_mesh(solid_path)
    require_closed_partition(solid)
    conformal_interface_metrics(fluid, solid, 0.0)

    fluid_lines = named_line_elements(fluid, {"Airfoil"})
    solid_lines = named_line_elements(solid, {"Interface", "Clamp"})
    fluid_sizes = cell_edge_size_map(fluid)
    solid_sizes = cell_edge_size_map(solid)

    tangential_sizes: list[float] = []
    fluid_wall_sizes: list[float] = []
    for line in fluid_lines:
        edge = tuple(sorted((line.node_a, line.node_b)))
        adjacent = fluid_sizes.get(edge, [])
        if len(adjacent) != 1:
            raise ValueError(
                f"l'arête Airfoil {edge} doit avoir une cellule fluide adjacente"
            )
        tangential_sizes.append(math.dist(fluid.nodes[line.node_a], fluid.nodes[line.node_b]))
        fluid_wall_sizes.append(adjacent[0])

    solid_skin_sizes: list[float] = []
    for line in solid_lines:
        edge = tuple(sorted((line.node_a, line.node_b)))
        adjacent = solid_sizes.get(edge, [])
        if len(adjacent) != 1:
            raise ValueError(
                f"l'arête structurelle {edge} doit avoir un triangle adjacent"
            )
        solid_skin_sizes.append(adjacent[0])

    solid_characteristic_sizes = tuple(
        math.sqrt(polygon_area(solid, (node_a, node_b, node_c)))
        for _, node_a, node_b, node_c in solid.triangles
    )
    return LevelMetrics(
        fluid_cell_count=len(fluid.triangles) + len(fluid.quadrilaterals),
        solid_cell_count=len(solid.triangles),
        interface_edge_count=len(fluid_lines),
        tangential_sizes=tuple(tangential_sizes),
        fluid_wall_sizes=tuple(fluid_wall_sizes),
        solid_skin_sizes=tuple(solid_skin_sizes),
        solid_characteristic_sizes=solid_characteristic_sizes,
    )


def print_level(name: str, metrics: LevelMetrics) -> None:
    print(
        f"{name}: cellules fluide/structure={metrics.fluid_cell_count}/"
        f"{metrics.solid_cell_count}, arêtes interface={metrics.interface_edge_count}"
    )
    print(
        "  pas tangentiel Airfoil p01/médiane/p99="
        f"{quantile(metrics.tangential_sizes, 0.01):.6e}/"
        f"{quantile(metrics.tangential_sizes, 0.50):.6e}/"
        f"{quantile(metrics.tangential_sizes, 0.99):.6e}"
    )
    print(
        "  pas normal médian fluide/structure="
        f"{quantile(metrics.fluid_wall_sizes, 0.50):.6e}/"
        f"{quantile(metrics.solid_skin_sizes, 0.50):.6e}, "
        "rapport structure/fluide="
        f"{quantile(metrics.solid_skin_sizes, 0.50) / quantile(metrics.fluid_wall_sizes, 0.50):.3f}"
    )
    print(
        "  taille caractéristique structure p01/médiane/p99="
        f"{quantile(metrics.solid_characteristic_sizes, 0.01):.6e}/"
        f"{quantile(metrics.solid_characteristic_sizes, 0.50):.6e}/"
        f"{quantile(metrics.solid_characteristic_sizes, 0.99):.6e}"
    )


def validate_refinement(coarse: LevelMetrics, fine: LevelMetrics) -> None:
    fluid_cell_ratio = fine.fluid_cell_count / coarse.fluid_cell_count
    solid_cell_ratio = fine.solid_cell_count / coarse.solid_cell_count
    edge_ratio = fine.interface_edge_count / coarse.interface_edge_count
    tangential_ratio = quantile(fine.tangential_sizes, 0.50) / quantile(
        coarse.tangential_sizes, 0.50
    )
    solid_size_ratio = quantile(fine.solid_characteristic_sizes, 0.50) / quantile(
        coarse.solid_characteristic_sizes, 0.50
    )
    if not 3.8 <= fluid_cell_ratio <= 4.2:
        raise ValueError(f"rapport de cellules fluide inattendu : {fluid_cell_ratio:.6f}")
    if not 3.5 <= solid_cell_ratio <= 4.5:
        raise ValueError(f"rapport de cellules structure inattendu : {solid_cell_ratio:.6f}")
    if not 1.95 <= edge_ratio <= 2.05:
        raise ValueError(f"rapport d'arêtes d'interface inattendu : {edge_ratio:.6f}")
    if not 0.42 <= tangential_ratio <= 0.58:
        raise ValueError(f"raffinement tangentiel incohérent : {tangential_ratio:.6f}")
    if not 0.42 <= solid_size_ratio <= 0.58:
        raise ValueError(f"raffinement intérieur solide incohérent : {solid_size_ratio:.6f}")
    print(
        "raffinement fin/grossier: cellules fluide="
        f"{fluid_cell_ratio:.3f}, cellules structure={solid_cell_ratio:.3f}, "
        f"arêtes={edge_ratio:.3f}, pas tangentiel={tangential_ratio:.3f}, "
        f"taille structure={solid_size_ratio:.3f}"
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coarse-fluid", type=Path, required=True)
    parser.add_argument("--coarse-solid", type=Path, required=True)
    parser.add_argument("--fine-fluid", type=Path, required=True)
    parser.add_argument("--fine-solid", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    coarse = metrics_for_level(arguments.coarse_fluid, arguments.coarse_solid)
    fine = metrics_for_level(arguments.fine_fluid, arguments.fine_solid)
    print_level("grossier (r1)", coarse)
    print_level("fin (r2)", fine)
    validate_refinement(coarse, fine)
    print(
        "Conclusion: le solide partage exactement le pas tangentiel du fluide et "
        "raffine son intérieur d'un facteur linéaire proche de deux. Aucun "
        "raffinement de peau structurel supplémentaire n'est requis pour ce "
        "modèle homogène; la couche limite normale reste propre au fluide."
    )


if __name__ == "__main__":
    main()
