#!/usr/bin/env python3
"""Régressions unitaires du contrat de connectivité de l'interface."""

from __future__ import annotations

import unittest

from validate_solid_interface import LineElement, Mesh, conformal_interface_metrics


def make_mesh(
    name: str,
    nodes: dict[int, tuple[float, float]],
    edges: tuple[tuple[int, int], ...],
) -> Mesh:
    physical_tag = 1
    return Mesh(
        nodes=nodes,
        physical_names={(1, physical_tag): name},
        lines=tuple(
            LineElement(physical_tag, index + 1, node_a, node_b)
            for index, (node_a, node_b) in enumerate(edges)
        ),
        triangles=(),
    )


def make_solid_mesh(
    nodes: dict[int, tuple[float, float]],
    edges: tuple[tuple[int, int], ...],
) -> Mesh:
    interface_tag = 1
    clamp_tag = 2
    return Mesh(
        nodes=nodes,
        physical_names={
            (1, interface_tag): "Interface",
            (1, clamp_tag): "Clamp",
        },
        lines=tuple(
            LineElement(
                clamp_tag if index == 0 else interface_tag,
                index + 1,
                node_a,
                node_b,
            )
            for index, (node_a, node_b) in enumerate(edges)
        ),
        triangles=(),
    )


class ConformalInterfaceMetricsTests(unittest.TestCase):
    nodes = {
        1: (0.0, 0.0),
        2: (1.0, 0.0),
        3: (1.0, 1.0),
        4: (0.0, 1.0),
    }
    perimeter = ((1, 2), (2, 3), (3, 4), (4, 1))

    def test_accepts_exact_nodes_and_edges(self) -> None:
        fluid = make_mesh("Airfoil", self.nodes, self.perimeter)
        solid = make_solid_mesh(self.nodes, self.perimeter)

        metrics = conformal_interface_metrics(fluid, solid, 0.0)

        self.assertEqual(metrics.fluid_node_count, 4)
        self.assertEqual(metrics.fluid_edge_count, 4)
        self.assertEqual(metrics.maximum_coordinate_gap, 0.0)
        self.assertEqual(metrics.maximum_edge_endpoint_gap, 0.0)

    def test_rejects_same_nodes_with_different_edges(self) -> None:
        fluid = make_mesh("Airfoil", self.nodes, self.perimeter)
        crossed_edges = ((1, 2), (2, 4), (4, 3), (3, 1))
        solid = make_solid_mesh(self.nodes, crossed_edges)

        with self.assertRaisesRegex(ValueError, "connectivité d'interface"):
            conformal_interface_metrics(fluid, solid, 0.0)

    def test_rejects_duplicate_physical_edge(self) -> None:
        fluid = make_mesh("Airfoil", self.nodes, self.perimeter)
        duplicated_edges = self.perimeter + ((1, 2),)
        solid = make_solid_mesh(self.nodes, duplicated_edges)

        with self.assertRaisesRegex(ValueError, "arête Interface/Clamp.*dupliquée"):
            conformal_interface_metrics(fluid, solid, 0.0)

    def test_rejects_coordinate_gap_at_zero_tolerance(self) -> None:
        fluid = make_mesh("Airfoil", self.nodes, self.perimeter)
        shifted_nodes = dict(self.nodes)
        shifted_nodes[3] = (1.0, 1.0 + 1.0e-12)
        solid = make_solid_mesh(shifted_nodes, self.perimeter)

        with self.assertRaisesRegex(ValueError, "interfaces non conformes"):
            conformal_interface_metrics(fluid, solid, 0.0)


if __name__ == "__main__":
    unittest.main()
