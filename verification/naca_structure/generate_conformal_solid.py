#!/usr/bin/env python3
"""Construit un solide dont le contour reprend exactement les arêtes Airfoil."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import tempfile

from validate_solid_interface import (
    LineElement,
    conformal_interface_metrics,
    named_line_elements,
    read_mesh,
    require_closed_partition,
    triangle_quality,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Génère un maillage solide triangulaire depuis le contour Airfoil "
            "d'un MSH fluide ASCII."
        )
    )
    parser.add_argument("--fluid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gmsh", default="gmsh")
    parser.add_argument("--angle-degrees", type=float, required=True)
    parser.add_argument("--resolution-factor", type=float, default=1.0)
    parser.add_argument("--interior-size", type=float, default=0.02)
    parser.add_argument("--algorithm", type=int, choices=(5, 6, 8), default=6)
    parser.add_argument("--smoothing-steps", type=int, default=5)
    return parser.parse_args()


def ordered_boundary(
    lines: tuple[LineElement, ...]
) -> tuple[list[int], list[LineElement]]:
    edge_by_nodes: dict[tuple[int, int], LineElement] = {}
    adjacency: dict[int, list[int]] = {}
    for line in lines:
        key = tuple(sorted((line.node_a, line.node_b)))
        if key in edge_by_nodes:
            raise ValueError("arête Airfoil dupliquée")
        edge_by_nodes[key] = line
        adjacency.setdefault(line.node_a, []).append(line.node_b)
        adjacency.setdefault(line.node_b, []).append(line.node_a)
    invalid_nodes = [node for node, neighbours in adjacency.items() if len(neighbours) != 2]
    if invalid_nodes:
        raise ValueError(
            "le contour Airfoil n'est pas une boucle simple : "
            f"{len(invalid_nodes)} nœud(s) de degré différent de deux"
        )

    start = min(adjacency)
    first_next = min(adjacency[start])
    ordered_nodes = [start]
    ordered_lines: list[LineElement] = []
    previous: int | None = None
    current = start
    next_node = first_next
    while True:
        key = tuple(sorted((current, next_node)))
        line = edge_by_nodes.get(key)
        if line is None:
            raise ValueError("connectivité Airfoil incohérente")
        ordered_lines.append(line)
        previous, current = current, next_node
        if current == start:
            break
        if len(ordered_lines) >= len(lines):
            raise ValueError("le contour Airfoil ne se ferme pas")
        ordered_nodes.append(current)
        candidates = [node for node in adjacency[current] if node != previous]
        if len(candidates) != 1:
            raise ValueError("branche ambiguë dans le contour Airfoil")
        next_node = candidates[0]

    if len(ordered_lines) != len(lines) or len(ordered_nodes) != len(adjacency):
        raise ValueError("le groupe Airfoil contient plusieurs boucles")
    return ordered_nodes, ordered_lines


def leading_edge_entity(
    nodes: dict[int, tuple[float, float]],
    ordered_nodes: list[int],
    ordered_lines: list[LineElement],
    angle_degrees: float,
) -> int:
    angle = math.radians(angle_degrees)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    global_pivot_x = 0.75

    def local_coordinates(node: int) -> tuple[float, float]:
        x, y = nodes[node]
        delta_x = x - global_pivot_x
        local_x = 0.25 + cosine * delta_x + sine * y
        local_y = -sine * delta_x + cosine * y
        return local_x, local_y

    leading_node = min(
        ordered_nodes,
        key=lambda node: (
            local_coordinates(node)[0],
            abs(local_coordinates(node)[1]),
            node,
        ),
    )
    incident_entities = {
        line.entity_tag
        for line in ordered_lines
        if leading_node in (line.node_a, line.node_b)
    }
    if len(incident_entities) != 1 or 0 in incident_entities:
        raise ValueError(
            "impossible d'identifier l'entité géométrique du nez dans le MSH fluide"
        )
    return incident_entities.pop()


def write_temporary_geometry(
    path: Path,
    nodes: dict[int, tuple[float, float]],
    ordered_nodes: list[int],
    ordered_lines: list[LineElement],
    nose_entity: int,
    mesh_size: float,
    algorithm: int,
    smoothing_steps: int,
) -> None:
    point_ids = {node: index + 1 for index, node in enumerate(ordered_nodes)}
    lines = [
        'SetFactory("Built-in");',
        "",
        "// Contour copié arête par arête depuis le groupe physique Airfoil.",
    ]
    for node in ordered_nodes:
        x, y = nodes[node]
        lines.append(
            f"Point({point_ids[node]}) = "
            f"{{{x:.17g}, {y:.17g}, 0, {mesh_size:.17g}}};"
        )

    line_ids: list[int] = []
    clamp_ids: list[int] = []
    interface_ids: list[int] = []
    for index, source_line in enumerate(ordered_lines):
        node_a = ordered_nodes[index]
        node_b = ordered_nodes[(index + 1) % len(ordered_nodes)]
        line_id = index + 1
        line_ids.append(line_id)
        lines.append(f"Line({line_id}) = {{{point_ids[node_a]}, {point_ids[node_b]}}};")
        if source_line.entity_tag == nose_entity:
            clamp_ids.append(line_id)
        else:
            interface_ids.append(line_id)
    if not clamp_ids or not interface_ids:
        raise ValueError("partition Clamp/Interface vide sur le contour dérivé")

    joined_lines = ", ".join(str(line_id) for line_id in line_ids)
    joined_clamp = ", ".join(str(line_id) for line_id in clamp_ids)
    joined_interface = ", ".join(str(line_id) for line_id in interface_ids)
    lines.extend(
        [
            "",
            f"Curve Loop(1) = {{{joined_lines}}};",
            "Plane Surface(1) = {1};",
            f"Transfinite Curve {{{joined_lines}}} = 2 Using Progression 1.0;",
            f'Physical Curve("Clamp") = {{{joined_clamp}}};',
            f'Physical Curve("Interface") = {{{joined_interface}}};',
            'Physical Surface("Structure") = {1};',
            f"Mesh.Algorithm = {algorithm};",
            f"Mesh.MeshSizeMin = {0.25 * mesh_size:.17g};",
            f"Mesh.MeshSizeMax = {mesh_size:.17g};",
            "Mesh.MeshSizeFromPoints = 0;",
            "Mesh.MeshSizeFromCurvature = 1;",
            "Mesh.MeshSizeExtendFromBoundary = 1;",
            "Mesh.ElementOrder = 1;",
            "Mesh.MshFileVersion = 4.1;",
            "Mesh.Binary = 0;",
            f"Mesh.Smoothing = {smoothing_steps};",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    arguments = parse_arguments()
    fluid_path = arguments.fluid.resolve()
    output_path = arguments.output.resolve()
    if not fluid_path.is_file():
        raise ValueError(f"maillage fluide absent : {fluid_path}")
    if output_path == fluid_path or (
        output_path.exists() and output_path.samefile(fluid_path)
    ):
        raise ValueError("la sortie solide ne peut pas écraser le maillage fluide")
    if output_path.exists() and not output_path.is_file():
        raise ValueError(f"la sortie n'est pas un fichier régulier : {output_path}")
    if not output_path.parent.is_dir():
        raise ValueError(f"dossier de sortie absent : {output_path.parent}")
    if not math.isfinite(arguments.angle_degrees):
        raise ValueError("angle géométrique non fini")
    if not (
        math.isfinite(arguments.resolution_factor)
        and arguments.resolution_factor > 0.0
        and math.isfinite(arguments.interior_size)
        and arguments.interior_size > 0.0
    ):
        raise ValueError("résolution ou taille intérieure invalide")
    if arguments.smoothing_steps < 0:
        raise ValueError("le nombre d'itérations de lissage doit être positif ou nul")

    fluid = read_mesh(fluid_path)
    airfoil_lines = named_line_elements(fluid, {"Airfoil"})
    ordered_nodes, ordered_lines = ordered_boundary(airfoil_lines)
    expected_edge_count = (
        math.ceil(24.0 * arguments.resolution_factor)
        + 2 * math.ceil(16.0 * arguments.resolution_factor)
        + 2 * math.ceil(32.0 * arguments.resolution_factor)
        + math.ceil(2.0 * arguments.resolution_factor)
    )
    if len(ordered_lines) != expected_edge_count:
        raise ValueError(
            "resolution_factor incohérent avec le contour Airfoil : "
            f"attendu={expected_edge_count}, lu={len(ordered_lines)}"
        )
    nose_entity = leading_edge_entity(
        fluid.nodes,
        ordered_nodes,
        ordered_lines,
        arguments.angle_degrees,
    )
    mesh_size = arguments.interior_size / arguments.resolution_factor
    with tempfile.TemporaryDirectory(
        prefix=".pde-conformal-solid-", dir=output_path.parent
    ) as temporary_directory:
        geometry = Path(temporary_directory) / "solid-from-fluid.geo"
        temporary_output = Path(temporary_directory) / "solid.msh"
        write_temporary_geometry(
            geometry,
            fluid.nodes,
            ordered_nodes,
            ordered_lines,
            nose_entity,
            mesh_size,
            arguments.algorithm,
            arguments.smoothing_steps,
        )
        completed = subprocess.run(
            [
                arguments.gmsh,
                "-2",
                str(geometry),
                "-format",
                "msh41",
                "-o",
                str(temporary_output),
                "-nt",
                "1",
                "-v",
                "2",
            ],
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"Gmsh a échoué avec le code {completed.returncode}")
        if not temporary_output.is_file():
            raise RuntimeError("Gmsh n'a pas produit le maillage solide demandé")
        solid = read_mesh(temporary_output)
        require_closed_partition(solid)
        conformal_interface_metrics(fluid, solid, 0.0)
        minimum_quality, percentile_one_quality, _ = triangle_quality(solid)
        if minimum_quality < 0.4 or percentile_one_quality < 0.7:
            raise ValueError(
                "qualité du solide insuffisante : "
                f"min={minimum_quality:.6f}, p01={percentile_one_quality:.6f}"
            )
        temporary_output.replace(output_path)


if __name__ == "__main__":
    main()
