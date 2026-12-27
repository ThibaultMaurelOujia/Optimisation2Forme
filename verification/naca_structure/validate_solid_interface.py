#!/usr/bin/env python3
"""Vérifie un maillage solide MSH ASCII et sa conformité à un profil fluide."""

from __future__ import annotations

import argparse
import math
import shlex
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Mesh:
    nodes: dict[int, tuple[float, float]]
    physical_names: dict[tuple[int, int], str]
    lines: tuple["LineElement", ...]
    triangles: tuple[tuple[int, int, int, int], ...]
    quadrilaterals: tuple[tuple[int, int, int, int, int], ...] = ()


@dataclass(frozen=True)
class LineElement:
    physical_tag: int
    entity_tag: int
    node_a: int
    node_b: int


@dataclass(frozen=True)
class InterfaceMetrics:
    fluid_node_count: int
    solid_node_count: int
    fluid_edge_count: int
    solid_edge_count: int
    maximum_coordinate_gap: float
    maximum_edge_endpoint_gap: float


def section(lines: list[str], name: str) -> list[str]:
    begin = lines.index(f"${name}")
    end = lines.index(f"$End{name}", begin + 1)
    return lines[begin + 1 : end]


def read_physical_names(lines: list[str]) -> dict[tuple[int, int], str]:
    entries = section(lines, "PhysicalNames")
    count = int(entries[0])
    result: dict[tuple[int, int], str] = {}
    for entry in entries[1 : count + 1]:
        fields = shlex.split(entry)
        result[(int(fields[0]), int(fields[1]))] = fields[2]
    return result


def read_msh2(path: Path, lines: list[str]) -> Mesh:
    physical_names = read_physical_names(lines)
    node_entries = section(lines, "Nodes")
    nodes: dict[int, tuple[float, float]] = {}
    for entry in node_entries[1 : int(node_entries[0]) + 1]:
        fields = entry.split()
        nodes[int(fields[0])] = (float(fields[1]), float(fields[2]))

    line_elements: list[LineElement] = []
    triangles: list[tuple[int, int, int, int]] = []
    quadrilaterals: list[tuple[int, int, int, int, int]] = []
    element_entries = section(lines, "Elements")
    for entry in element_entries[1 : int(element_entries[0]) + 1]:
        fields = [int(value) for value in entry.split()]
        element_type = fields[1]
        tag_count = fields[2]
        physical_tag = fields[3] if tag_count > 0 else 0
        entity_tag = fields[4] if tag_count > 1 else 0
        element_nodes = fields[3 + tag_count :]
        if element_type == 1:
            line_elements.append(
                LineElement(physical_tag, entity_tag, element_nodes[0], element_nodes[1])
            )
        elif element_type == 2:
            triangles.append(
                (physical_tag, element_nodes[0], element_nodes[1], element_nodes[2])
            )
        elif element_type == 3:
            quadrilaterals.append(
                (
                    physical_tag,
                    element_nodes[0],
                    element_nodes[1],
                    element_nodes[2],
                    element_nodes[3],
                )
            )
    return Mesh(
        nodes,
        physical_names,
        tuple(line_elements),
        tuple(triangles),
        tuple(quadrilaterals),
    )


def read_entities_msh4(lines: list[str]) -> dict[tuple[int, int], tuple[int, ...]]:
    entries = section(lines, "Entities")
    counts = [int(value) for value in entries[0].split()]
    result: dict[tuple[int, int], tuple[int, ...]] = {}
    offset = 1
    for dimension, count in enumerate(counts):
        for entry in entries[offset : offset + count]:
            fields = entry.split()
            physical_count_index = 4 if dimension == 0 else 7
            physical_count = int(fields[physical_count_index])
            physical_tags = tuple(
                int(value)
                for value in fields[
                    physical_count_index + 1 : physical_count_index + 1 + physical_count
                ]
            )
            result[(dimension, int(fields[0]))] = physical_tags
        offset += count
    return result


def read_msh4(path: Path, lines: list[str]) -> Mesh:
    physical_names = read_physical_names(lines)
    entity_physical_tags = read_entities_msh4(lines)

    node_tokens = iter(" ".join(section(lines, "Nodes")).split())
    block_count = int(next(node_tokens))
    node_count = int(next(node_tokens))
    next(node_tokens)
    next(node_tokens)
    nodes: dict[int, tuple[float, float]] = {}
    for _ in range(block_count):
        entity_dimension = int(next(node_tokens))
        next(node_tokens)
        parametric = int(next(node_tokens))
        block_node_count = int(next(node_tokens))
        node_tags = [int(next(node_tokens)) for _ in range(block_node_count)]
        for node_tag in node_tags:
            x = float(next(node_tokens))
            y = float(next(node_tokens))
            next(node_tokens)
            if parametric:
                for _ in range(entity_dimension):
                    next(node_tokens)
            nodes[node_tag] = (x, y)
    if len(nodes) != node_count:
        raise ValueError(f"{path}: nombre de nœuds MSH 4.1 incohérent")

    nodes_per_element = {1: 2, 2: 3, 3: 4, 15: 1}
    element_tokens = iter(" ".join(section(lines, "Elements")).split())
    element_block_count = int(next(element_tokens))
    next(element_tokens)
    next(element_tokens)
    next(element_tokens)
    line_elements: list[LineElement] = []
    triangles: list[tuple[int, int, int, int]] = []
    quadrilaterals: list[tuple[int, int, int, int, int]] = []
    for _ in range(element_block_count):
        entity_dimension = int(next(element_tokens))
        entity_tag = int(next(element_tokens))
        element_type = int(next(element_tokens))
        block_element_count = int(next(element_tokens))
        if element_type not in nodes_per_element:
            raise ValueError(f"{path}: type d'élément MSH {element_type} non pris en charge")
        physical_tags = entity_physical_tags.get((entity_dimension, entity_tag), ())
        for _ in range(block_element_count):
            next(element_tokens)
            element_nodes = [
                int(next(element_tokens)) for _ in range(nodes_per_element[element_type])
            ]
            for physical_tag in physical_tags:
                if element_type == 1:
                    line_elements.append(
                        LineElement(
                            physical_tag,
                            entity_tag,
                            element_nodes[0],
                            element_nodes[1],
                        )
                    )
                elif element_type == 2:
                    triangles.append(
                        (
                            physical_tag,
                            element_nodes[0],
                            element_nodes[1],
                            element_nodes[2],
                        )
                    )
                elif element_type == 3:
                    quadrilaterals.append(
                        (
                            physical_tag,
                            element_nodes[0],
                            element_nodes[1],
                            element_nodes[2],
                            element_nodes[3],
                        )
                    )
    return Mesh(
        nodes,
        physical_names,
        tuple(line_elements),
        tuple(triangles),
        tuple(quadrilaterals),
    )


def read_mesh(path: Path) -> Mesh:
    lines = path.read_text(encoding="utf-8").splitlines()
    mesh_format = section(lines, "MeshFormat")[0].split()
    if mesh_format[1] != "0":
        raise ValueError(f"{path}: seul le format MSH ASCII est pris en charge")
    if mesh_format[0] == "2.2":
        mesh = read_msh2(path, lines)
    elif mesh_format[0] == "4.1":
        mesh = read_msh4(path, lines)
    else:
        raise ValueError(f"{path}: format MSH {mesh_format[0]} non pris en charge")
    if not mesh.nodes or not mesh.lines:
        raise ValueError(f"{path}: nœuds ou segments physiques absents")
    return mesh


def named_line_elements(mesh: Mesh, names: set[str]) -> tuple[LineElement, ...]:
    result: list[LineElement] = []
    found: set[str] = set()
    for line in mesh.lines:
        name = mesh.physical_names.get((1, line.physical_tag), "")
        if name in names:
            found.add(name)
            result.append(line)
    missing = names - found
    if missing:
        raise ValueError(f"groupes de courbes absents : {sorted(missing)}")
    return tuple(result)


def named_line_nodes(mesh: Mesh, names: set[str]) -> set[int]:
    result: set[int] = set()
    for line in named_line_elements(mesh, names):
        result.update((line.node_a, line.node_b))
    return result


def triangle_quality(mesh: Mesh) -> tuple[float, float, float]:
    structure_tags = {
        tag
        for (dimension, tag), name in mesh.physical_names.items()
        if dimension == 2 and name == "Structure"
    }
    if not structure_tags:
        raise ValueError("groupe surfacique Structure absent")
    qualities: list[float] = []
    for physical_tag, node_a, node_b, node_c in mesh.triangles:
        if physical_tag not in structure_tags:
            continue
        a = mesh.nodes[node_a]
        b = mesh.nodes[node_b]
        c = mesh.nodes[node_c]
        twice_area = abs(
            (b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])
        )
        edge_square_sum = (
            math.dist(a, b) ** 2 + math.dist(b, c) ** 2 + math.dist(c, a) ** 2
        )
        if twice_area <= 0.0 or edge_square_sum <= 0.0:
            raise ValueError("triangle dégénéré dans Structure")
        qualities.append(2.0 * math.sqrt(3.0) * twice_area / edge_square_sum)
    if not qualities:
        raise ValueError("aucun triangle physique Structure")
    qualities.sort()

    def quantile(probability: float) -> float:
        position = probability * (len(qualities) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        weight = position - lower
        return (1.0 - weight) * qualities[lower] + weight * qualities[upper]

    return qualities[0], quantile(0.01), quantile(0.5)


def require_closed_partition(mesh: Mesh) -> None:
    boundary_edge_list = [
        tuple(sorted((line.node_a, line.node_b))) for line in mesh.lines
    ]
    boundary_edges = set(boundary_edge_list)
    if len(boundary_edges) != len(boundary_edge_list):
        raise ValueError("segment physique du contour solide dupliqué")
    incidence: dict[tuple[int, int], int] = {}
    for _, node_a, node_b, node_c in mesh.triangles:
        for edge in ((node_a, node_b), (node_b, node_c), (node_c, node_a)):
            key = tuple(sorted(edge))
            incidence[key] = incidence.get(key, 0) + 1
    triangle_boundary = {edge for edge, count in incidence.items() if count == 1}
    invalid = [count for count in incidence.values() if count not in (1, 2)]
    if invalid:
        raise ValueError("topologie triangulaire non-manifold")
    if triangle_boundary != boundary_edges:
        raise ValueError("Interface + Clamp ne partitionnent pas le contour solide")


def conformal_interface_metrics(
    fluid: Mesh, solid: Mesh, tolerance: float
) -> InterfaceMetrics:
    fluid_lines = named_line_elements(fluid, {"Airfoil"})
    solid_lines = named_line_elements(solid, {"Interface", "Clamp"})
    fluid_nodes = sorted({node for line in fluid_lines for node in (line.node_a, line.node_b)})
    solid_nodes = sorted({node for line in solid_lines for node in (line.node_a, line.node_b)})
    if len(fluid_nodes) != len(solid_nodes):
        raise ValueError(
            "nombre de nœuds d'interface différent : "
            f"fluide={len(fluid_nodes)}, solide={len(solid_nodes)}"
        )
    # Un tri lexicographique est ambigu au voisinage du bord d'attaque : deux
    # points supérieur/inférieur peuvent avoir des abscisses indiscernables à
    # l'arrondi. On construit donc une bijection géométrique explicite.
    unmatched = set(solid_nodes)
    node_mapping: dict[int, int] = {}
    maximum_coordinate_gap = 0.0
    for fluid_node in fluid_nodes:
        fluid_point = fluid.nodes[fluid_node]
        closest_node = min(
            unmatched,
            key=lambda node: (math.dist(fluid_point, solid.nodes[node]), node),
        )
        gap = math.dist(fluid_point, solid.nodes[closest_node])
        if gap > tolerance:
            raise ValueError(
                "interfaces non conformes : "
                f"nœud fluide {fluid_node}, écart {gap:.6e} > {tolerance:.6e}"
            )
        node_mapping[fluid_node] = closest_node
        unmatched.remove(closest_node)
        maximum_coordinate_gap = max(maximum_coordinate_gap, gap)
    if unmatched:
        raise ValueError("bijection incomplète des nœuds d'interface")

    fluid_edge_list = [
        tuple(sorted((line.node_a, line.node_b))) for line in fluid_lines
    ]
    solid_edge_list = [
        tuple(sorted((line.node_a, line.node_b))) for line in solid_lines
    ]
    if len(set(fluid_edge_list)) != len(fluid_edge_list):
        raise ValueError("arête Airfoil fluide dupliquée")
    if len(set(solid_edge_list)) != len(solid_edge_list):
        raise ValueError("arête Interface/Clamp solide dupliquée")
    mapped_fluid_edges = {
        tuple(sorted((node_mapping[node_a], node_mapping[node_b])))
        for node_a, node_b in fluid_edge_list
    }
    solid_edges = set(solid_edge_list)
    if mapped_fluid_edges != solid_edges:
        missing = len(solid_edges - mapped_fluid_edges)
        extra = len(mapped_fluid_edges - solid_edges)
        raise ValueError(
            "connectivité d'interface différente : "
            f"arêtes solides absentes={missing}, arêtes fluides en trop={extra}"
        )

    maximum_edge_endpoint_gap = 0.0
    for line in fluid_lines:
        for fluid_node in (line.node_a, line.node_b):
            solid_node = node_mapping[fluid_node]
            maximum_edge_endpoint_gap = max(
                maximum_edge_endpoint_gap,
                math.dist(fluid.nodes[fluid_node], solid.nodes[solid_node]),
            )
    return InterfaceMetrics(
        fluid_node_count=len(fluid_nodes),
        solid_node_count=len(solid_nodes),
        fluid_edge_count=len(fluid_lines),
        solid_edge_count=len(solid_lines),
        maximum_coordinate_gap=maximum_coordinate_gap,
        maximum_edge_endpoint_gap=maximum_edge_endpoint_gap,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fluid", type=Path, required=True)
    parser.add_argument("--solid", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=5.0e-11)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not math.isfinite(arguments.tolerance) or arguments.tolerance < 0.0:
        raise ValueError("la tolérance doit être finie et positive ou nulle")
    fluid = read_mesh(arguments.fluid)
    solid = read_mesh(arguments.solid)
    require_closed_partition(solid)
    metrics = conformal_interface_metrics(fluid, solid, arguments.tolerance)
    minimum, p01, median = triangle_quality(solid)
    print(
        f"interface: nœuds fluide/solide={metrics.fluid_node_count}/"
        f"{metrics.solid_node_count}, arêtes fluide/solide="
        f"{metrics.fluid_edge_count}/{metrics.solid_edge_count}, "
        f"écart_nœud_max={metrics.maximum_coordinate_gap:.6e}, "
        f"écart_extrémité_arête_max={metrics.maximum_edge_endpoint_gap:.6e}"
    )
    print(
        f"Structure: triangles={len(solid.triangles)}, "
        f"qualité_min={minimum:.6f}, p01={p01:.6f}, médiane={median:.6f}"
    )


if __name__ == "__main__":
    main()
