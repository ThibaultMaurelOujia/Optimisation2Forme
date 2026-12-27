#!/usr/bin/env python3
"""Produit une vue SVG déterministe des arêtes d'un maillage VTK 2D."""

from __future__ import annotations

import argparse
from pathlib import Path

from analyze_trailing_edge import read_mesh


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trace les arêtes d'un maillage VTK legacy ASCII dans un SVG."
    )
    parser.add_argument("vtk", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
        help="fenêtre physique ; la boîte du maillage est utilisée par défaut",
    )
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.width <= 0 or arguments.height <= 0:
        raise ValueError("les dimensions SVG doivent être strictement positives")

    lines = arguments.vtk.read_text(encoding="utf-8").splitlines()
    points, cells = read_mesh(lines)
    if not points or not cells:
        raise ValueError("le VTK ne contient pas de maillage 2D")

    if arguments.bounds is None:
        x_min = min(point[0] for point in points)
        x_max = max(point[0] for point in points)
        y_min = min(point[1] for point in points)
        y_max = max(point[1] for point in points)
    else:
        x_min, x_max, y_min, y_max = arguments.bounds
    if not x_max > x_min or not y_max > y_min:
        raise ValueError("la fenêtre physique est vide")

    margin = 12.0
    scale = min(
        (arguments.width - 2.0 * margin) / (x_max - x_min),
        (arguments.height - 2.0 * margin) / (y_max - y_min),
    )
    x_offset = 0.5 * (arguments.width - scale * (x_max - x_min))
    y_offset = 0.5 * (arguments.height - scale * (y_max - y_min))

    def project(point: tuple[float, float]) -> tuple[float, float]:
        return (
            x_offset + scale * (point[0] - x_min),
            arguments.height - y_offset - scale * (point[1] - y_min),
        )

    edge_counts: dict[tuple[int, int], int] = {}
    for cell in cells:
        for local, first in enumerate(cell):
            second = cell[(local + 1) % len(cell)]
            edge = (first, second) if first < second else (second, first)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    internal_segments: list[str] = []
    boundary_segments: list[str] = []
    for edge, count in edge_counts.items():
        first = project(points[edge[0]])
        second = project(points[edge[1]])
        # Le navigateur coupe lui-même les segments hors fenêtre.
        segment = (
            f"M{first[0]:.3f},{first[1]:.3f}"
            f"L{second[0]:.3f},{second[1]:.3f}"
        )
        if count == 1:
            boundary_segments.append(segment)
        elif count == 2:
            internal_segments.append(segment)
        else:
            raise ValueError(f"arête non-manifold {edge} partagée par {count} cellules")

    svg = "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'width="{arguments.width}" height="{arguments.height}" '
                f'viewBox="0 0 {arguments.width} {arguments.height}">'
            ),
            '<rect width="100%" height="100%" fill="white"/>',
            (
                '<path d="'
                + "".join(internal_segments)
                + '" fill="none" stroke="#9aa3ad" stroke-width="0.55"/>'
            ),
            (
                '<path d="'
                + "".join(boundary_segments)
                + '" fill="none" stroke="#111827" stroke-width="1.5"/>'
            ),
            "</svg>",
        ]
    )
    arguments.output.write_text(svg, encoding="utf-8")
    print(
        f"SVG écrit : {arguments.output} "
        f"({len(cells)} cellules, {len(edge_counts)} arêtes)"
    )


if __name__ == "__main__":
    main()
