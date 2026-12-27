#!/usr/bin/env python3
"""Tests déterministes du diagnostic de bord de fuite NACA."""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import analyze_trailing_edge as analyzer


POINTS: list[analyzer.Point] = [
    (1.0, 0.1),
    (1.0, -0.1),
    (0.8, 0.1),
    (0.8, 0.3),
    (1.0, 0.3),
    (1.2, -0.1),
    (1.2, 0.1),
    (0.8, -0.1),
    (0.8, -0.3),
    (1.0, -0.3),
]

CELLS = [
    [2, 0, 4, 3],
    [1, 5, 6, 0],
    [8, 9, 1, 7],
]

COEFFICIENTS = [1.0, 5.0, -1.0]


def make_arguments(*trailing_edge_arguments: str) -> argparse.Namespace:
    return analyzer.parse_arguments(
        [
            "fixture.vtk",
            *trailing_edge_arguments,
            "--downstream-min",
            "0.05",
            "--downstream-max",
            "0.15",
            "--half-height",
            "0.11",
        ]
    )


def write_fixture(path: Path) -> None:
    lines = [
        "# vtk DataFile Version 3.0",
        "fixture",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {len(POINTS)} double",
        *(f"{point[0]} {point[1]} 0" for point in POINTS),
        f"CELLS {len(CELLS)} {sum(len(cell) + 1 for cell in CELLS)}",
        *(f"{len(cell)} {' '.join(str(node) for node in cell)}" for cell in CELLS),
        f"CELL_TYPES {len(CELLS)}",
        *("9" for _ in CELLS),
        f"CELL_DATA {len(CELLS)}",
        "SCALARS pressure_coefficient double 1",
        "LOOKUP_TABLE default",
        *(str(value) for value in COEFFICIENTS),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TrailingEdgeAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.centers = [analyzer.cell_center(POINTS, cell) for cell in CELLS]

    def test_historical_single_tip_cli_is_preserved(self) -> None:
        arguments = make_arguments("--te-x", "1.0", "--te-y", "0.1")
        targets = analyzer.match_targets(arguments, POINTS)

        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].node, 0)
        metrics = analyzer.compute_region_metrics(
            POINTS,
            CELLS,
            self.centers,
            COEFFICIENTS,
            targets,
            arguments.downstream_min,
            arguments.downstream_max,
            arguments.half_height,
        )
        self.assertEqual(metrics.incident_cells, (0, 1))
        self.assertAlmostEqual(metrics.incident_area, 0.08)
        self.assertAlmostEqual(metrics.downstream_extent, 0.2)
        self.assertAlmostEqual(metrics.incident_mean, 3.0)

    def test_finite_tip_union_deduplicates_shared_wake_cell(self) -> None:
        arguments = make_arguments(
            "--te-upper",
            "1.0",
            "0.1",
            "--te-lower",
            "1.0",
            "-0.1",
        )
        targets = analyzer.match_targets(arguments, POINTS)

        upper = analyzer.compute_region_metrics(
            POINTS,
            CELLS,
            self.centers,
            COEFFICIENTS,
            [targets[0]],
            arguments.downstream_min,
            arguments.downstream_max,
            arguments.half_height,
        )
        lower = analyzer.compute_region_metrics(
            POINTS,
            CELLS,
            self.centers,
            COEFFICIENTS,
            [targets[1]],
            arguments.downstream_min,
            arguments.downstream_max,
            arguments.half_height,
        )
        combined = analyzer.compute_region_metrics(
            POINTS,
            CELLS,
            self.centers,
            COEFFICIENTS,
            targets,
            arguments.downstream_min,
            arguments.downstream_max,
            arguments.half_height,
        )

        self.assertEqual(upper.incident_cells, (0, 1))
        self.assertEqual(lower.incident_cells, (1, 2))
        self.assertEqual(combined.incident_cells, (0, 1, 2))
        self.assertAlmostEqual(upper.incident_area, 0.08)
        self.assertAlmostEqual(lower.incident_area, 0.08)
        self.assertAlmostEqual(combined.incident_area, 0.12)
        self.assertAlmostEqual(combined.incident_mean, 5.0 / 3.0)
        self.assertAlmostEqual(combined.downstream_extent, 0.2)

    def test_finite_cli_reports_both_tips_and_union(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vtk = Path(directory) / "finite.vtk"
            write_fixture(vtk)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                analyzer.main(
                    [
                        str(vtk),
                        "--te-upper",
                        "1.0",
                        "0.1",
                        "--te-lower",
                        "1.0",
                        "-0.1",
                        "--downstream-min",
                        "0.05",
                        "--downstream-max",
                        "0.15",
                        "--half-height",
                        "0.11",
                    ]
                )

        report = output.getvalue()
        self.assertIn("bord de fuite supérieur:", report)
        self.assertIn("bord de fuite inférieur:", report)
        self.assertIn("bord de fuite ensemble (union sans double comptage):", report)
        combined_report = report.split("union sans double comptage):", maxsplit=1)[1]
        self.assertIn("cellules partagées      : 1", combined_report)
        self.assertIn("cellules incidentes     : 3", combined_report)
        self.assertIn("aire incidente          : 1.200000000e-01", combined_report)

    def test_finite_mode_rejects_two_coordinates_matching_one_node(self) -> None:
        arguments = make_arguments(
            "--te-upper",
            "1.0",
            "0.1001",
            "--te-lower",
            "1.0",
            "0.0999",
        )
        with self.assertRaisesRegex(ValueError, "même nœud"):
            analyzer.match_targets(arguments, POINTS)


if __name__ == "__main__":
    unittest.main()
