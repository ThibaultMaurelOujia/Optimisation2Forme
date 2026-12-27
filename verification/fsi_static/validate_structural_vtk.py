#!/usr/bin/env python3
"""Valide deux sorties VTK structurelles obtenues avec t et 2t."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path


class ValidationError(RuntimeError):
    """Erreur de contrat lisible par CTest."""


@dataclass(frozen=True)
class StructuralVtk:
    points: tuple[tuple[float, float, float], ...]
    cells: tuple[tuple[int, ...], ...]
    vectors: dict[str, tuple[tuple[float, float, float], ...]]
    scalars: dict[str, tuple[float, ...]]


REQUIRED_VECTORS = ("displacement", "transferred_force")
REQUIRED_SCALARS = (
    "strain_xx",
    "strain_yy",
    "engineering_shear_xy",
    "stress_xx",
    "stress_yy",
    "stress_xy",
    "von_mises",
)
RELATIVE_TOLERANCE = 5.0e-9


def unique_line(lines: list[str], expected: str, path: Path) -> int:
    matches = [index for index, line in enumerate(lines) if line == expected]
    if len(matches) != 1:
        raise ValidationError(
            f"{path}: ligne {expected!r} attendue une fois, trouvée {len(matches)} fois"
        )
    return matches[0]


def parse_count_header(lines: list[str], keyword: str, path: Path) -> tuple[int, int]:
    matches = [index for index, line in enumerate(lines) if line.startswith(keyword + " ")]
    if len(matches) != 1:
        raise ValidationError(
            f"{path}: en-tête {keyword} attendu une fois, trouvé {len(matches)} fois"
        )
    index = matches[0]
    tokens = lines[index].split()
    if len(tokens) < 2:
        raise ValidationError(f"{path}: en-tête {keyword} incomplet")
    try:
        count = int(tokens[1])
    except ValueError as error:
        raise ValidationError(f"{path}: effectif {keyword} invalide") from error
    if count <= 0:
        raise ValidationError(f"{path}: effectif {keyword} non positif")
    return index, count


def parse_float_triplet(line: str, path: Path, field: str) -> tuple[float, float, float]:
    tokens = line.split()
    if len(tokens) != 3:
        raise ValidationError(f"{path}: triplet invalide dans {field}")
    try:
        values = tuple(float(token) for token in tokens)
    except ValueError as error:
        raise ValidationError(f"{path}: valeur non numérique dans {field}") from error
    if not all(math.isfinite(value) for value in values):
        raise ValidationError(f"{path}: valeur non finie dans {field}")
    return values[0], values[1], values[2]


def parse_structural_vtk(path: Path) -> StructuralVtk:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValidationError(f"sortie VTK absente ou vide : {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if len(lines) < 5 or lines[0] != "# vtk DataFile Version 3.0" or "ASCII" not in lines[:4]:
        raise ValidationError(f"{path}: en-tête VTK legacy ASCII invalide")

    points_header, point_count = parse_count_header(lines, "POINTS", path)
    points_end = points_header + 1 + point_count
    if points_end > len(lines):
        raise ValidationError(f"{path}: bloc POINTS tronqué")
    points = tuple(
        parse_float_triplet(line, path, "POINTS")
        for line in lines[points_header + 1 : points_end]
    )

    cells_header, cell_count = parse_count_header(lines, "CELLS", path)
    cell_tokens = lines[cells_header].split()
    if len(cell_tokens) != 3:
        raise ValidationError(f"{path}: en-tête CELLS invalide")
    try:
        declared_connectivity_size = int(cell_tokens[2])
    except ValueError as error:
        raise ValidationError(f"{path}: taille de connectivité invalide") from error
    cells_end = cells_header + 1 + cell_count
    if cells_end > len(lines):
        raise ValidationError(f"{path}: bloc CELLS tronqué")
    cells: list[tuple[int, ...]] = []
    actual_connectivity_size = 0
    for line in lines[cells_header + 1 : cells_end]:
        try:
            values = tuple(int(token) for token in line.split())
        except ValueError as error:
            raise ValidationError(f"{path}: connectivité non entière") from error
        if not values or values[0] != len(values) - 1 or values[0] != 6:
            raise ValidationError(f"{path}: une cellule structurelle n'est pas un triangle P2")
        if any(node < 0 or node >= point_count for node in values[1:]):
            raise ValidationError(f"{path}: indice nodal hors bornes")
        cells.append(values[1:])
        actual_connectivity_size += len(values)
    if actual_connectivity_size != declared_connectivity_size:
        raise ValidationError(f"{path}: taille de connectivité incohérente")

    point_data_header, point_data_count = parse_count_header(lines, "POINT_DATA", path)
    cell_data_header, cell_data_count = parse_count_header(lines, "CELL_DATA", path)
    if point_data_count != point_count or cell_data_count != cell_count:
        raise ValidationError(f"{path}: effectif de champ incompatible avec le maillage")
    if point_data_header >= cell_data_header:
        raise ValidationError(f"{path}: ordre POINT_DATA/CELL_DATA invalide")

    vectors: dict[str, tuple[tuple[float, float, float], ...]] = {}
    for name in REQUIRED_VECTORS:
        header = unique_line(lines, f"VECTORS {name} double", path)
        end = header + 1 + point_count
        if header <= point_data_header or end > cell_data_header:
            raise ValidationError(f"{path}: bloc vectoriel {name} mal placé ou tronqué")
        vectors[name] = tuple(
            parse_float_triplet(line, path, name) for line in lines[header + 1 : end]
        )

    scalars: dict[str, tuple[float, ...]] = {}
    for name in REQUIRED_SCALARS:
        header = unique_line(lines, f"SCALARS {name} double 1", path)
        if header + 1 >= len(lines) or lines[header + 1] != "LOOKUP_TABLE default":
            raise ValidationError(f"{path}: table de lecture absente pour {name}")
        end = header + 2 + cell_count
        if header <= cell_data_header or end > len(lines):
            raise ValidationError(f"{path}: bloc scalaire {name} mal placé ou tronqué")
        try:
            values = tuple(float(line) for line in lines[header + 2 : end])
        except ValueError as error:
            raise ValidationError(f"{path}: valeur non numérique dans {name}") from error
        if not all(math.isfinite(value) for value in values):
            raise ValidationError(f"{path}: valeur non finie dans {name}")
        scalars[name] = values

    return StructuralVtk(points, tuple(cells), vectors, scalars)


def flattened_vectors(
    vectors: tuple[tuple[float, float, float], ...],
) -> tuple[float, ...]:
    return tuple(component for vector in vectors for component in vector)


def require_scaled_close(
    reference: tuple[float, ...], candidate: tuple[float, ...], scale_factor: float, label: str
) -> tuple[float, float]:
    if len(reference) != len(candidate):
        raise ValidationError(f"{label}: effectifs différents")
    expected = tuple(scale_factor * value for value in reference)
    scale = max((abs(value) for value in expected), default=0.0)
    maximum_error = max(
        (abs(actual - target) for actual, target in zip(candidate, expected)), default=0.0
    )
    tolerance = RELATIVE_TOLERANCE * max(scale, sys.float_info.min)
    if maximum_error > tolerance:
        raise ValidationError(
            f"{label}: erreur max {maximum_error:.6e} > tolérance {tolerance:.6e}"
        )
    return maximum_error, tolerance


def maximum_planar_norm(vectors: tuple[tuple[float, float, float], ...]) -> float:
    return max((math.hypot(x, y) for x, y, _ in vectors), default=0.0)


def validate_pair(unit_vtk: StructuralVtk, double_vtk: StructuralVtk) -> None:
    if unit_vtk.points != double_vtk.points or unit_vtk.cells != double_vtk.cells:
        raise ValidationError("les deux sorties n'emploient pas exactement le même maillage")

    for name in REQUIRED_VECTORS:
        for vector in unit_vtk.vectors[name] + double_vtk.vectors[name]:
            if vector[2] != 0.0:
                raise ValidationError(f"{name}: composante hors plan non nulle")

    displacement_unit = flattened_vectors(unit_vtk.vectors["displacement"])
    displacement_double = flattened_vectors(double_vtk.vectors["displacement"])
    force_unit = flattened_vectors(unit_vtk.vectors["transferred_force"])
    force_double = flattened_vectors(double_vtk.vectors["transferred_force"])

    require_scaled_close(displacement_unit, displacement_double, 1.0, "déplacement invariant")
    force_error, force_tolerance = require_scaled_close(
        force_unit, force_double, 2.0, "force nodale multipliée par deux"
    )
    for name in REQUIRED_SCALARS:
        require_scaled_close(unit_vtk.scalars[name], double_vtk.scalars[name], 1.0, name)

    maximum_force = maximum_planar_norm(unit_vtk.vectors["transferred_force"])
    maximum_displacement = maximum_planar_norm(unit_vtk.vectors["displacement"])
    maximum_von_mises = max(unit_vtk.scalars["von_mises"])
    if not (maximum_force > 0.0 and maximum_displacement > 0.0 and maximum_von_mises > 0.0):
        raise ValidationError("le smoke est trivial : force, déplacement ou von Mises est nul")

    print(
        "[OK] VTK structurels : "
        f"{len(unit_vtk.points)} nœuds P2, {len(unit_vtk.cells)} triangles P2, "
        f"max|F_t=1|={maximum_force:.6e} N, "
        f"max|u|={maximum_displacement:.6e} m, "
        f"max(von Mises)={maximum_von_mises:.6e} Pa"
    )
    print(
        "[OK] épaisseur 1 -> 2 : déplacement/strain/stress invariants, "
        f"force nodale x2 (erreur max={force_error:.3e}, tolérance={force_tolerance:.3e})"
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valide le VTK pde_fsi et l'invariance du modèle 2D sous t -> 2t."
    )
    parser.add_argument("unit_thickness_vtk", type=Path)
    parser.add_argument("double_thickness_vtk", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    try:
        unit_vtk = parse_structural_vtk(arguments.unit_thickness_vtk)
        double_vtk = parse_structural_vtk(arguments.double_thickness_vtk)
        validate_pair(unit_vtk, double_vtk)
    except (OSError, ValidationError) as error:
        print(f"[ERREUR] validation FSI statique : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
