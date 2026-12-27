#!/usr/bin/env python3
"""Valide et convertit la scene parametrique de la chambre.

Le JSON reste la source de verite. Ce script standard-library produit :

- une geometrie Gmsh legere pour l'inspection interactive ;
- les vecteurs binaires contigus attendus par une grille structuree ;
- un VTK de controle a resolution reduite pour ParaView.

Le VTK est un diagnostic de voxelisation. Le fichier Gmsh est un apercu CAD et
ne doit pas etre maille pour remplacer la grille cartesienne du solveur.
"""

from __future__ import annotations

import argparse
from array import array
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Iterable, Sequence


WALL_NAMES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
PRIVATE_SCENE_NAME = "bedroom_v0.scene.json"
PRIVATE_SCENARIOS_NAME = "bedroom_v0.scenarios.json"
EXAMPLE_SCENE_NAME = "room_example.scene.json"
EXAMPLE_SCENARIOS_NAME = "room_example.scenarios.json"
SCENARIO_OPERATIONS = {
    "add_materials",
    "add_solids",
    "add_surface_patches",
    "add_visual_only_boxes",
    "remove_visual_only_groups",
    "translate_solid_groups",
}


@dataclass(frozen=True)
class Grid:
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float

    @property
    def cell_count(self) -> int:
        return self.nx * self.ny * self.nz

    def index(self, i: int, j: int, k: int) -> int:
        return (k * self.ny + j) * self.nx + i


@dataclass(frozen=True)
class ScenarioSelection:
    name: str
    components: tuple[str, ...]
    status: str


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value: object, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length or not all(
        _finite_number(component) for component in value
    ):
        raise ValueError(f"{label} doit contenir {length} nombres finis")
    return [float(component) for component in value]


def load_scene(path: Path) -> dict:
    try:
        scene = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"impossible de lire la scene {path}: {error}") from error
    if not isinstance(scene, dict):
        raise ValueError("la racine de la scene doit etre un objet JSON")
    validate_scene(scene)
    return scene


def load_scenario_catalog(path: Path) -> dict:
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"impossible de lire les scenarios {path}: {error}") from error
    if not isinstance(catalog, dict):
        raise ValueError("la racine du catalogue de scenarios doit etre un objet JSON")
    validate_scenario_catalog(catalog)
    return catalog


def _string_list(value: object, label: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{label} doit etre une liste de chaines non vides")
    if len(value) != len(set(value)):
        raise ValueError(f"{label} contient un doublon")
    return value


def validate_scenario_catalog(catalog: dict) -> None:
    if catalog.get("schema") != "pde-acoustics-scenarios" or catalog.get("version") != 1:
        raise ValueError("schema de catalogue de scenarios inconnu")
    if not isinstance(catalog.get("base_scene"), str) or not catalog["base_scene"]:
        raise ValueError("base_scene absent du catalogue de scenarios")
    if not isinstance(catalog.get("status"), str) or not catalog["status"]:
        raise ValueError("le catalogue doit expliciter le statut provisoire des variantes")

    components = catalog.get("components")
    if not isinstance(components, dict):
        raise ValueError("section components absente du catalogue de scenarios")
    for name, component in components.items():
        if not isinstance(name, str) or not name or not isinstance(component, dict):
            raise ValueError("composant de scenario invalide")
        if not isinstance(component.get("status"), str) or not component["status"]:
            raise ValueError(f"components.{name}.status absent")
        unknown = set(component) - SCENARIO_OPERATIONS - {"status"}
        if unknown:
            raise ValueError(f"components.{name}: operations inconnues {sorted(unknown)}")
        for operation in (
            "add_materials",
            "add_solids",
            "add_surface_patches",
            "add_visual_only_boxes",
            "translate_solid_groups",
        ):
            if operation in component and not isinstance(component[operation], list):
                raise ValueError(f"components.{name}.{operation} doit etre une liste")
        if "remove_visual_only_groups" in component:
            _string_list(
                component["remove_visual_only_groups"],
                f"components.{name}.remove_visual_only_groups",
            )
        for position, translation in enumerate(component.get("translate_solid_groups", [])):
            if not isinstance(translation, dict) or set(translation) != {"group", "offset"}:
                raise ValueError(
                    f"components.{name}.translate_solid_groups[{position}] invalide"
                )
            if not isinstance(translation["group"], str) or not translation["group"]:
                raise ValueError(
                    f"components.{name}.translate_solid_groups[{position}].group invalide"
                )
            _vector(
                translation["offset"],
                3,
                f"components.{name}.translate_solid_groups[{position}].offset",
            )

    scenarios = catalog.get("scenarios")
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("section scenarios vide")
    for name, scenario in scenarios.items():
        if not isinstance(name, str) or not name or not isinstance(scenario, dict):
            raise ValueError("scenario invalide")
        if set(scenario) != {"label", "status", "components"}:
            raise ValueError(f"scenarios.{name}: champs invalides")
        if not isinstance(scenario["label"], str) or not scenario["label"]:
            raise ValueError(f"scenarios.{name}.label invalide")
        if not isinstance(scenario["status"], str) or not scenario["status"]:
            raise ValueError(f"scenarios.{name}.status invalide")
        selected = _string_list(scenario["components"], f"scenarios.{name}.components")
        unknown = [component for component in selected if component not in components]
        if unknown:
            raise ValueError(f"scenarios.{name}: composants inconnus {unknown}")


def compose_scene(
    base_scene: dict, catalog: dict, scenario_name: str
) -> tuple[dict, ScenarioSelection]:
    validate_scene(base_scene)
    validate_scenario_catalog(catalog)
    scenarios = catalog["scenarios"]
    if scenario_name not in scenarios:
        available = ", ".join(sorted(scenarios))
        raise ValueError(f"scenario inconnu {scenario_name!r}; choix disponibles: {available}")

    scenario = scenarios[scenario_name]
    selected_components = tuple(scenario["components"])
    composed = copy.deepcopy(base_scene)
    for component_name in selected_components:
        component = catalog["components"][component_name]
        composed["materials"].extend(copy.deepcopy(component.get("add_materials", [])))

        for translation in component.get("translate_solid_groups", []):
            group = translation["group"]
            offset = _vector(translation["offset"], 3, f"translation du groupe {group}")
            matching = [solid for solid in composed["solids"] if solid.get("group") == group]
            if not matching:
                raise ValueError(f"aucun solide du groupe {group!r} a translater")
            for solid in matching:
                solid["lower"] = [solid["lower"][axis] + offset[axis] for axis in range(3)]
                solid["upper"] = [solid["upper"][axis] + offset[axis] for axis in range(3)]
                previous = solid.get("confidence", "")
                solid["confidence"] = (
                    f"{previous}; translation de scenario {offset} (hypothese provisoire)"
                ).strip("; ")

        for group in component.get("remove_visual_only_groups", []):
            previous_count = len(composed.get("visual_only_boxes", []))
            composed["visual_only_boxes"] = [
                box
                for box in composed.get("visual_only_boxes", [])
                if box.get("group") != group
            ]
            if len(composed["visual_only_boxes"]) == previous_count:
                raise ValueError(f"aucune boite visuelle du groupe {group!r} a retirer")

        composed["solids"].extend(copy.deepcopy(component.get("add_solids", [])))
        composed["surface_patches"].extend(
            copy.deepcopy(component.get("add_surface_patches", []))
        )
        composed.setdefault("visual_only_boxes", []).extend(
            copy.deepcopy(component.get("add_visual_only_boxes", []))
        )

    if selected_components:
        composed["name"] = f"{base_scene['name']}__{scenario_name}"
    validate_scene(composed)
    return composed, ScenarioSelection(
        name=scenario_name,
        components=selected_components,
        status=scenario["status"],
    )


def material_maps(scene: dict) -> tuple[dict[str, dict], dict[int, dict]]:
    by_name: dict[str, dict] = {}
    by_id: dict[int, dict] = {}
    for material in scene["materials"]:
        name = material["name"]
        identifier = material["id"]
        by_name[name] = material
        by_id[identifier] = material
    return by_name, by_id


def _validate_box(box: dict, extent: Sequence[float], known_materials: set[str], label: str) -> None:
    if not isinstance(box, dict) or not isinstance(box.get("name"), str) or not box["name"]:
        raise ValueError(f"{label}: nom vide")
    lower = _vector(box.get("lower"), 3, f"{label}.lower")
    upper = _vector(box.get("upper"), 3, f"{label}.upper")
    if any(low < 0.0 or high <= low or high > limit for low, high, limit in zip(lower, upper, extent)):
        raise ValueError(f"{label}: boite hors de la chambre ou de taille nulle")
    if box.get("material") not in known_materials:
        raise ValueError(f"{label}: materiau inconnu {box.get('material')!r}")


def _boxes_overlap(first: dict, second: dict) -> bool:
    return all(
        max(float(first["lower"][axis]), float(second["lower"][axis]))
        < min(float(first["upper"][axis]), float(second["upper"][axis])) - 1.0e-12
        for axis in range(3)
    )


def _patches_overlap(first: dict, second: dict) -> bool:
    if first["wall"] != second["wall"]:
        return False
    return all(
        max(float(first["lower"][axis]), float(second["lower"][axis]))
        < min(float(first["upper"][axis]), float(second["upper"][axis])) - 1.0e-12
        for axis in range(2)
    )


def _wall_limits(wall: str, extent: Sequence[float]) -> tuple[float, float]:
    if wall in ("x_min", "x_max"):
        return float(extent[1]), float(extent[2])
    if wall in ("y_min", "y_max"):
        return float(extent[0]), float(extent[2])
    if wall in ("z_min", "z_max"):
        return float(extent[0]), float(extent[1])
    raise ValueError(f"mur inconnu {wall!r}")


def validate_scene(scene: dict) -> None:
    if scene.get("schema") != "pde-acoustics-scene" or scene.get("version") != 1:
        raise ValueError("schema de scene acoustique inconnu")
    if scene.get("units") != "m":
        raise ValueError("la scene doit utiliser les metres")
    room = scene.get("room")
    if not isinstance(room, dict):
        raise ValueError("section room absente")
    extent = _vector(room.get("extent"), 3, "room.extent")
    if any(value <= 0.0 for value in extent):
        raise ValueError("les dimensions de la chambre doivent etre positives")

    materials = scene.get("materials")
    if not isinstance(materials, list) or not materials:
        raise ValueError("bibliotheque de materiaux vide")
    names: set[str] = set()
    identifiers: set[int] = set()
    for position, material in enumerate(materials):
        if not isinstance(material, dict):
            raise ValueError(f"materials[{position}] invalide")
        name = material.get("name")
        identifier = material.get("id")
        color = material.get("color")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"materials[{position}].name vide ou duplique")
        if not isinstance(identifier, int) or isinstance(identifier, bool) or not 1 <= identifier <= 65535:
            raise ValueError(f"materials[{position}].id hors de [1,65535]")
        if identifier in identifiers:
            raise ValueError(f"identifiant de materiau duplique: {identifier}")
        if (
            not isinstance(color, list)
            or len(color) != 3
            or any(not isinstance(channel, int) or isinstance(channel, bool) or not 0 <= channel <= 255 for channel in color)
        ):
            raise ValueError(f"materials[{position}].color invalide")
        names.add(name)
        identifiers.add(identifier)
    if identifiers != set(range(1, len(materials) + 1)):
        raise ValueError("les identifiants de materiaux doivent etre contigus a partir de 1")
    if room.get("default_wall_material") not in names:
        raise ValueError("materiau de mur par defaut inconnu")

    solids = scene.get("solids")
    if not isinstance(solids, list):
        raise ValueError("section solids absente")
    object_names: set[str] = set()
    for position, box in enumerate(solids):
        _validate_box(box, extent, names, f"solids[{position}]")
        if box["name"] in object_names:
            raise ValueError(f"nom d'objet duplique: {box['name']}")
        object_names.add(box["name"])
    for first_index, first in enumerate(solids):
        for second in solids[first_index + 1 :]:
            if _boxes_overlap(first, second):
                raise ValueError(f"solides qui se chevauchent: {first['name']} et {second['name']}")

    patches = scene.get("surface_patches")
    if not isinstance(patches, list):
        raise ValueError("section surface_patches absente")
    patch_names: set[str] = set()
    for position, patch in enumerate(patches):
        if not isinstance(patch, dict) or not isinstance(patch.get("name"), str) or not patch["name"]:
            raise ValueError(f"surface_patches[{position}].name invalide")
        if patch["name"] in patch_names:
            raise ValueError(f"nom de patch duplique: {patch['name']}")
        patch_names.add(patch["name"])
        wall = patch.get("wall")
        if wall not in WALL_NAMES:
            raise ValueError(f"surface_patches[{position}].wall invalide")
        lower = _vector(patch.get("lower"), 2, f"surface_patches[{position}].lower")
        upper = _vector(patch.get("upper"), 2, f"surface_patches[{position}].upper")
        limits = _wall_limits(wall, extent)
        if any(low < 0.0 or high <= low or high > limit for low, high, limit in zip(lower, upper, limits)):
            raise ValueError(f"surface_patches[{position}] hors du mur")
        if patch.get("material") not in names:
            raise ValueError(f"surface_patches[{position}]: materiau inconnu")
        kind = patch.get("kind", "material")
        if kind not in ("material", "opening"):
            raise ValueError(f"surface_patches[{position}].kind invalide")
        if kind == "opening" and patch.get("boundary_model") != "radiative_proxy_unqualified":
            raise ValueError(
                f"surface_patches[{position}]: une ouverture doit expliciter son proxy radiatif"
            )
    for first_index, first in enumerate(patches):
        for second in patches[first_index + 1 :]:
            if _patches_overlap(first, second):
                raise ValueError(
                    f"patches qui se chevauchent sur {first['wall']}: "
                    f"{first['name']} et {second['name']}"
                )

    visual_boxes = scene.get("visual_only_boxes", [])
    if not isinstance(visual_boxes, list):
        raise ValueError("visual_only_boxes doit etre une liste")
    visual_names: set[str] = set()
    for position, box in enumerate(visual_boxes):
        _validate_box(box, extent, names, f"visual_only_boxes[{position}]")
        if box["name"] in visual_names:
            raise ValueError(f"nom de boite visuelle duplique: {box['name']}")
        visual_names.add(box["name"])

    probes = scene.get("probes", [])
    if not isinstance(probes, list):
        raise ValueError("probes doit etre une liste")
    probe_names: set[str] = set()
    for position, probe in enumerate(probes):
        if not isinstance(probe, dict) or not isinstance(probe.get("name"), str) or not probe["name"]:
            raise ValueError(f"probes[{position}].name invalide")
        if probe["name"] in probe_names:
            raise ValueError(f"nom de sonde duplique: {probe['name']}")
        probe_names.add(probe["name"])
        coordinates = _vector(probe.get("position"), 3, f"probes[{position}].position")
        if any(value < 0.0 or value > limit for value, limit in zip(coordinates, extent)):
            raise ValueError(f"probes[{position}] hors de la chambre")


def make_grid(extent: Sequence[float], target_spacing: float) -> Grid:
    if not math.isfinite(target_spacing) or target_spacing <= 0.0:
        raise ValueError("le pas cible doit etre strictement positif")
    counts = [max(1, math.ceil(value / target_spacing - 1.0e-12)) for value in extent]
    return Grid(
        counts[0],
        counts[1],
        counts[2],
        float(extent[0]) / counts[0],
        float(extent[1]) / counts[1],
        float(extent[2]) / counts[2],
    )


def _index_bounds(lower: float, upper: float, spacing: float, count: int) -> tuple[int, int]:
    first = max(0, math.floor(lower / spacing))
    last = min(count, math.ceil(upper / spacing))
    return first, last


def voxelize_solids(scene: dict, grid: Grid) -> array:
    by_name, _ = material_maps(scene)
    values = array("H", [0]) * grid.cell_count
    for solid in scene["solids"]:
        material = by_name[solid["material"]]["id"]
        lower = solid["lower"]
        upper = solid["upper"]
        i_begin, i_end = _index_bounds(lower[0], upper[0], grid.dx, grid.nx)
        j_begin, j_end = _index_bounds(lower[1], upper[1], grid.dy, grid.ny)
        k_begin, k_end = _index_bounds(lower[2], upper[2], grid.dz, grid.nz)
        selected = 0
        for k in range(k_begin, k_end):
            z = (k + 0.5) * grid.dz
            if not lower[2] <= z < upper[2]:
                continue
            for j in range(j_begin, j_end):
                y = (j + 0.5) * grid.dy
                if not lower[1] <= y < upper[1]:
                    continue
                row = (k * grid.ny + j) * grid.nx
                for i in range(i_begin, i_end):
                    x = (i + 0.5) * grid.dx
                    if lower[0] <= x < upper[0]:
                        cell = row + i
                        if values[cell] != 0:
                            raise ValueError(
                                f"chevauchement voxelise dans {solid['name']} a l'indice {cell}"
                            )
                        values[cell] = material
                        selected += 1
        if selected == 0:
            raise ValueError(f"{solid['name']} ne contient aucun centre de voxel")
    return values


def _wall_shape(wall: str, grid: Grid) -> tuple[int, int, float, float]:
    if wall in ("x_min", "x_max"):
        return grid.ny, grid.nz, grid.dy, grid.dz
    if wall in ("y_min", "y_max"):
        return grid.nx, grid.nz, grid.dx, grid.dz
    if wall in ("z_min", "z_max"):
        return grid.nx, grid.ny, grid.dx, grid.dy
    raise ValueError(f"mur inconnu {wall}")


def make_wall_vectors(scene: dict, grid: Grid) -> dict[str, array]:
    by_name, _ = material_maps(scene)
    default = by_name[scene["room"]["default_wall_material"]]["id"]
    result: dict[str, array] = {}
    for wall in WALL_NAMES:
        first_count, second_count, _, _ = _wall_shape(wall, grid)
        result[wall] = array("H", [default]) * (first_count * second_count)

    for patch in scene["surface_patches"]:
        wall = patch["wall"]
        material = by_name[patch["material"]]["id"]
        lower = patch["lower"]
        upper = patch["upper"]
        first_count, second_count, first_spacing, second_spacing = _wall_shape(wall, grid)
        changed = 0
        values = result[wall]
        for second in range(second_count):
            second_coordinate = (second + 0.5) * second_spacing
            if not lower[1] <= second_coordinate < upper[1]:
                continue
            row = second * first_count
            for first in range(first_count):
                first_coordinate = (first + 0.5) * first_spacing
                if lower[0] <= first_coordinate < upper[0]:
                    values[row + first] = material
                    changed += 1
        if changed == 0:
            raise ValueError(f"le patch {patch['name']} ne contient aucun centre de face")
    return result


def make_boundary_hint(scene: dict, grid: Grid, walls: dict[str, array]) -> array:
    by_name, _ = material_maps(scene)
    default = by_name[scene["room"]["default_wall_material"]]["id"]
    result = array("H", [0]) * grid.cell_count

    for wall, values in walls.items():
        first_count, second_count, _, _ = _wall_shape(wall, grid)
        for second in range(second_count):
            row = second * first_count
            for first in range(first_count):
                material = values[row + first]
                if material == default:
                    continue
                if wall == "x_min":
                    i, j, k = 0, first, second
                elif wall == "x_max":
                    i, j, k = grid.nx - 1, first, second
                elif wall == "y_min":
                    i, j, k = first, 0, second
                elif wall == "y_max":
                    i, j, k = first, grid.ny - 1, second
                elif wall == "z_min":
                    i, j, k = first, second, 0
                else:
                    i, j, k = first, second, grid.nz - 1
                result[grid.index(i, j, k)] = material
    return result


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    return cleaned or "unnamed"


def _patch_preview_box(patch: dict, extent: Sequence[float], thickness: float) -> tuple[list[float], list[float]]:
    wall = patch["wall"]
    first, second = patch["lower"]
    first_high, second_high = patch["upper"]
    if wall == "x_min":
        return [0.0, first, second], [thickness, first_high, second_high]
    if wall == "x_max":
        return [extent[0] - thickness, first, second], [extent[0], first_high, second_high]
    if wall == "y_min":
        return [first, 0.0, second], [first_high, thickness, second_high]
    if wall == "y_max":
        return [first, extent[1] - thickness, second], [first_high, extent[1], second_high]
    if wall == "z_min":
        return [first, second, 0.0], [first_high, second_high, thickness]
    return [first, second, extent[2] - thickness], [first_high, second_high, extent[2]]


def write_gmsh(
    path: Path,
    scene: dict,
    scene_path: Path,
    scenario_path: Path,
    selection: ScenarioSelection,
) -> None:
    by_name, _ = material_maps(scene)
    extent = scene["room"]["extent"]
    lines = [
        f'// Genere depuis {scene_path.name} avec le scenario {selection.name}.',
        f'// Catalogue : {scenario_path.name}; composants : {", ".join(selection.components) or "aucun"}.',
        f'// Statut : {selection.status}',
        '// Ne pas editer a la main.',
        '// Apercu CAD uniquement : la simulation utilise une grille cartesienne.',
        'SetFactory("OpenCASCADE");',
        'Geometry.Volumes = 1;',
        'Geometry.Surfaces = 1;',
        'General.Axes = 1;',
        f'General.AxesMinX = {-0.1}; General.AxesMaxX = {extent[0] + 0.1};',
        f'General.AxesMinY = {-0.1}; General.AxesMaxY = {extent[1] + 0.1};',
        f'General.AxesMinZ = {0.0}; General.AxesMaxZ = {extent[2] + 0.1};',
        '',
    ]
    tag = 1
    groups: dict[str, list[int]] = {}

    def add_box(name: str, group: str, lower: Sequence[float], upper: Sequence[float], material: str) -> None:
        nonlocal tag
        size = [upper[axis] - lower[axis] for axis in range(3)]
        color = by_name[material]["color"]
        lines.append(f'// {name}')
        lines.append(
            f'Box({tag}) = {{{lower[0]:.9g}, {lower[1]:.9g}, {lower[2]:.9g}, '
            f'{size[0]:.9g}, {size[1]:.9g}, {size[2]:.9g}}};'
        )
        lines.append(f'Color {{{color[0]}, {color[1]}, {color[2]}}} {{ Volume{{{tag}}}; }}')
        groups.setdefault(_safe_name(group), []).append(tag)
        tag += 1

    shell_thickness = 0.025
    wall_material = scene["room"]["default_wall_material"]
    shell_boxes = [
        ("floor", [0.0, 0.0, -shell_thickness], [extent[0], extent[1], 0.0]),
        ("headboard_wall", [0.0, -shell_thickness, 0.0], [extent[0], 0.0, extent[2]]),
        ("window_wall", [extent[0], 0.0, 0.0], [extent[0] + shell_thickness, extent[1], extent[2]]),
    ]
    entry_openings = [
        patch
        for patch in scene["surface_patches"]
        if patch.get("kind") == "opening" and patch["wall"] == "y_max"
    ]
    if len(entry_openings) > 1:
        raise ValueError("l'apercu ne prend en charge qu'une ouverture sur le mur d'entree")
    if not entry_openings:
        shell_boxes.append(
            ("entry_wall", [0.0, extent[1], 0.0], [extent[0], extent[1] + shell_thickness, extent[2]])
        )
    else:
        opening = entry_openings[0]
        x_min, z_min = opening["lower"]
        x_max, z_max = opening["upper"]
        candidates = [
            ("entry_wall_left", [0.0, extent[1], 0.0], [x_min, extent[1] + shell_thickness, extent[2]]),
            ("entry_wall_right", [x_max, extent[1], 0.0], [extent[0], extent[1] + shell_thickness, extent[2]]),
            ("entry_wall_below_opening", [x_min, extent[1], 0.0], [x_max, extent[1] + shell_thickness, z_min]),
            ("doorway_lintel", [x_min, extent[1], z_max], [x_max, extent[1] + shell_thickness, extent[2]]),
        ]
        shell_boxes.extend(
            candidate
            for candidate in candidates
            if all(upper > lower for lower, upper in zip(candidate[1], candidate[2]))
        )
    # Un solide de pleine hauteur ancré à l'origine (par exemple un placard)
    # ferme déjà cette portion du côté gauche dans l'aperçu.
    left_wall_start = max(
        (
            solid["upper"][1]
            for solid in scene["solids"]
            if all(coordinate == 0.0 for coordinate in solid["lower"])
            and solid["upper"][2] == extent[2]
        ),
        default=0.0,
    )
    if left_wall_start < extent[1]:
        shell_boxes.append(
            ("left_entry_wall", [-shell_thickness, left_wall_start, 0.0], [0.0, extent[1], extent[2]])
        )
    for name, lower, upper in shell_boxes:
        add_box(name, "room_shell", lower, upper, wall_material)

    for solid in scene["solids"]:
        add_box(solid["name"], solid.get("group", solid["name"]), solid["lower"], solid["upper"], solid["material"])

    preview_thickness = 0.012
    for patch in scene["surface_patches"]:
        if patch.get("kind") == "opening":
            continue
        lower, upper = _patch_preview_box(patch, extent, preview_thickness)
        add_box(
            patch["name"],
            patch.get("group", patch["name"]),
            lower,
            upper,
            patch["material"],
        )

    for visual in scene.get("visual_only_boxes", []):
        add_box(
            visual["name"],
            visual.get("group", visual["name"]),
            visual["lower"],
            visual["upper"],
            visual["material"],
        )

    for probe in scene.get("probes", []):
        color = [214, 65, 64]
        coordinates = probe["position"]
        lines.append(f'// sonde {probe["name"]}')
        lines.append(
            f'Sphere({tag}) = {{{coordinates[0]:.9g}, {coordinates[1]:.9g}, '
            f'{coordinates[2]:.9g}, 0.035}};'
        )
        lines.append(f'Color {{{color[0]}, {color[1]}, {color[2]}}} {{ Volume{{{tag}}}; }}')
        groups.setdefault("sondes_provisoires", []).append(tag)
        tag += 1

    lines.append("")
    for group, tags in groups.items():
        joined = ", ".join(str(value) for value in tags)
        lines.append(f'Physical Volume("{group}") = {{{joined}}};')
    lines.append("")
    lines.append('// Le plafond reste volontairement ouvert dans cet apercu.')
    lines.append("// Le linteau est present; seule l'embrasure vers le couloir reste ouverte.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_little_endian_array(path: Path, values: array) -> None:
    if values.itemsize not in (1, 2):
        raise ValueError("type de vecteur binaire inattendu")
    output = array(values.typecode, values)
    if sys.byteorder != "little" and output.itemsize > 1:
        output.byteswap()
    path.write_bytes(output.tobytes())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_vector_bundle(
    output_dir: Path,
    scene_path: Path,
    scenario_path: Path,
    selection: ScenarioSelection,
    scene: dict,
    grid: Grid,
    cells: array,
    walls: dict[str, array],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, dict] = {}

    cell_path = output_dir / "cell_material_id.u16"
    _write_little_endian_array(cell_path, cells)
    arrays["cell_material_id"] = {
        "path": cell_path.name,
        "type": "uint16_le",
        "count": len(cells),
        "order": "(k * ny + j) * nx + i; x contiguous",
        "sha256": _sha256(cell_path),
    }

    for wall, values in walls.items():
        wall_path = output_dir / f"wall_{wall}_material_id.u16"
        _write_little_endian_array(wall_path, values)
        arrays[f"wall_{wall}_material_id"] = {
            "path": wall_path.name,
            "type": "uint16_le",
            "count": len(values),
            "sha256": _sha256(wall_path),
        }

    active_count = sum(1 for value in cells if value == 0)
    metadata = {
        "schema": "pde-acoustics-vector-bundle",
        "version": 1,
        "source_scene": str(scene_path.resolve()),
        "source_scene_sha256": _sha256(scene_path),
        "composed_scene_sha256": _json_sha256(scene),
        "scenario": {
            "name": selection.name,
            "status": selection.status,
            "components": list(selection.components),
            "source": str(scenario_path.resolve()),
            "source_sha256": _sha256(scenario_path),
        },
        "units": "m",
        "grid": {
            "nx": grid.nx,
            "ny": grid.ny,
            "nz": grid.nz,
            "dx": grid.dx,
            "dy": grid.dy,
            "dz": grid.dz,
            "cell_count": grid.cell_count,
            "active_air_cell_count": active_count,
        },
        "materials": scene["materials"],
        "arrays": arrays,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata_path


def _write_ascii_values(output, values: Iterable[int], chunk_size: int = 65536) -> None:
    chunk: list[str] = []
    for value in values:
        chunk.append(str(value))
        if len(chunk) == chunk_size:
            output.write("\n".join(chunk) + "\n")
            chunk.clear()
    if chunk:
        output.write("\n".join(chunk) + "\n")


def write_vtk(
    path: Path,
    grid: Grid,
    cells: array,
    boundary_hint: array,
    scenario_name: str = "complete",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as output:
        output.write("# vtk DataFile Version 3.0\n")
        output.write(f"Chambre v0 - scenario {scenario_name} - controle de voxelisation\n")
        output.write("ASCII\nDATASET STRUCTURED_POINTS\n")
        output.write(f"DIMENSIONS {grid.nx + 1} {grid.ny + 1} {grid.nz + 1}\n")
        output.write("ORIGIN 0 0 0\n")
        output.write(f"SPACING {grid.dx:.17g} {grid.dy:.17g} {grid.dz:.17g}\n")
        output.write(f"CELL_DATA {grid.cell_count}\n")
        output.write("SCALARS solid_material_id unsigned_short 1\nLOOKUP_TABLE default\n")
        _write_ascii_values(output, cells)
        output.write("SCALARS acoustic_cell unsigned_char 1\nLOOKUP_TABLE default\n")
        _write_ascii_values(output, (1 if value == 0 else 0 for value in cells))
        output.write("SCALARS boundary_patch_material_id unsigned_short 1\nLOOKUP_TABLE default\n")
        _write_ascii_values(output, boundary_hint)


def parse_arguments() -> argparse.Namespace:
    case_directory = Path(__file__).resolve().parent
    default_scene = case_directory / PRIVATE_SCENE_NAME
    default_scenarios = case_directory / PRIVATE_SCENARIOS_NAME
    if not (default_scene.is_file() and default_scenarios.is_file()):
        default_scene = case_directory / EXAMPLE_SCENE_NAME
        default_scenarios = case_directory / EXAMPLE_SCENARIOS_NAME
    parser = argparse.ArgumentParser(description="Genere l'apercu et les vecteurs d'une piece")
    parser.add_argument(
        "--scene",
        type=Path,
        default=default_scene,
        help="scene JSON source (cas local si present, sinon exemple fictif)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="dossier des vecteurs et du VTK (par defaut distinct pour chaque variante)",
    )
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=default_scenarios,
        help="catalogue JSON des composants et variantes",
    )
    parser.add_argument(
        "--scenario",
        default="complete",
        help="variante a composer parmi celles du catalogue (par defaut complete)",
    )
    parser.add_argument("--spacing", type=float, default=0.04, help="pas cible du controle voxelise")
    parser.add_argument(
        "--geo-out",
        type=Path,
        default=None,
        help="fichier Gmsh d'apercu (dossier de sortie pour l'exemple fictif)",
    )
    parser.add_argument("--no-vtk", action="store_true", help="n'ecrit pas le controle VTK")
    parser.add_argument("--no-raw", action="store_true", help="n'ecrit pas les vecteurs binaires")
    parser.add_argument("--check-only", action="store_true", help="valide seulement la scene")
    return parser.parse_args()


def resolve_output_paths(
    case_directory: Path,
    selection: ScenarioSelection,
    output_dir: Path | None,
    geo_out: Path | None,
    *,
    private_case: bool = True,
) -> tuple[Path, Path]:
    scenario_suffix = "" if selection.name == "complete" else f"_{_safe_name(selection.name)}"
    if private_case:
        temporary_root = Path("/private/tmp")
        if not temporary_root.is_dir():
            temporary_root = Path(tempfile.gettempdir())
        output_name = "pde-bedroom-v0" + scenario_suffix.replace("_", "-", 1)
        geometry_name = f"bedroom_v0{scenario_suffix}.geo"
    else:
        temporary_root = Path(tempfile.gettempdir())
        output_name = f"pde-acoustics-room{scenario_suffix}"
        geometry_name = f"room{scenario_suffix}.geo"
    resolved_output_dir = output_dir.resolve() if output_dir else temporary_root / output_name
    if geo_out is not None:
        resolved_geo_path = geo_out.resolve()
    elif private_case and selection.name == "complete":
        resolved_geo_path = case_directory.resolve() / geometry_name
    else:
        resolved_geo_path = resolved_output_dir / geometry_name
    return resolved_output_dir, resolved_geo_path


def main() -> int:
    arguments = parse_arguments()
    scene_path = arguments.scene.resolve()
    scenario_path = arguments.scenarios.resolve()
    try:
        base_scene = load_scene(scene_path)
        catalog = load_scenario_catalog(scenario_path)
        if catalog["base_scene"] != scene_path.name:
            raise ValueError(
                f"le catalogue cible {catalog['base_scene']!r}, pas {scene_path.name!r}"
            )
        scene, selection = compose_scene(base_scene, catalog, arguments.scenario)
        if arguments.check_only:
            print(
                f"Scene et scenario valides : {scene_path} + {selection.name} "
                f"({', '.join(selection.components) or 'aucun composant'})"
            )
            return 0

        case_directory = Path(__file__).resolve().parent
        private_case = scene_path == (case_directory / PRIVATE_SCENE_NAME).resolve()
        output_dir, geo_path = resolve_output_paths(
            case_directory,
            selection,
            arguments.output_dir,
            arguments.geo_out,
            private_case=private_case,
        )

        extent = scene["room"]["extent"]
        grid = make_grid(extent, arguments.spacing)
        cells = voxelize_solids(scene, grid)
        walls = make_wall_vectors(scene, grid)
        boundary_hint = make_boundary_hint(scene, grid, walls)

        write_gmsh(geo_path, scene, scene_path, scenario_path, selection)
        metadata_path = None
        if not arguments.no_raw:
            metadata_path = write_vector_bundle(
                output_dir,
                scene_path,
                scenario_path,
                selection,
                scene,
                grid,
                cells,
                walls,
            )
        stem = "bedroom_v0" if private_case else "room"
        suffix = "" if selection.name == "complete" else f"_{_safe_name(selection.name)}"
        vtk_name = f"{stem}{suffix}_voxels.vtk"
        vtk_path = output_dir / vtk_name
        if not arguments.no_vtk:
            write_vtk(vtk_path, grid, cells, boundary_hint, selection.name)

        active_count = sum(1 for value in cells if value == 0)
        print(f"Scene               : {scene_path}")
        print(f"Scenario            : {selection.name} ({', '.join(selection.components) or 'base'})")
        print(f"Etendue [m]         : {extent[0]} x {extent[1]} x {extent[2]}")
        print(f"Grille              : {grid.nx} x {grid.ny} x {grid.nz} = {grid.cell_count} voxels")
        print(f"Pas effectif [m]    : {grid.dx:.9g} x {grid.dy:.9g} x {grid.dz:.9g}")
        print(f"Voxels air/solides  : {active_count}/{grid.cell_count - active_count}")
        print(f"Apercu Gmsh         : {geo_path}")
        if metadata_path is not None:
            print(f"Vecteurs contigus   : {metadata_path.parent}")
        if not arguments.no_vtk:
            print(f"Controle ParaView   : {vtk_path}")
        return 0
    except (OSError, ValueError, OverflowError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
