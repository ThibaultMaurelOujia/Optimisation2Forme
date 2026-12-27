#!/usr/bin/env pvpython
"""Rend un apercu PNG d'un VTK de chambre avec les couleurs du manifeste."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paraview.simple import (  # type: ignore[import-not-found]
    ColorBy,
    GetActiveViewOrCreate,
    GetColorTransferFunction,
    LegacyVTKReader,
    Render,
    SaveScreenshot,
    Show,
    Threshold,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rend l'apercu voxelise d'une chambre")
    parser.add_argument("--input", required=True, type=Path, help="VTK genere par le preprocesseur")
    parser.add_argument("--output", required=True, type=Path, help="image PNG a produire")
    parser.add_argument(
        "--metadata",
        type=Path,
        help="manifeste; par defaut metadata.json a cote du VTK",
    )
    return parser.parse_args()


def load_materials(path: Path) -> list[dict]:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    materials = metadata.get("materials")
    if not isinstance(materials, list) or not materials:
        raise ValueError(f"bibliotheque de materiaux absente de {path}")
    return materials


def configure_categorical_colors(array_name: str, materials: list[dict]):
    lookup = GetColorTransferFunction(array_name)
    lookup.InterpretValuesAsCategories = 1
    lookup.Annotations = [
        value
        for material in materials
        for value in (str(material["id"]), str(material["label"]))
    ]
    lookup.IndexedColors = [
        channel / 255.0
        for material in materials
        for channel in material["color"]
    ]
    return lookup


def main() -> int:
    arguments = parse_arguments()
    vtk_path = arguments.input.resolve()
    output_path = arguments.output.resolve()
    metadata_path = (
        arguments.metadata.resolve()
        if arguments.metadata is not None
        else vtk_path.parent / "metadata.json"
    )
    materials = load_materials(metadata_path)
    maximum_identifier = max(int(material["id"]) for material in materials)

    reader = LegacyVTKReader(FileNames=[str(vtk_path)])
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [1400, 950]
    view.UseColorPaletteForBackground = 0
    view.Background = [0.96, 0.97, 0.98]

    outline = Show(reader, view)
    outline.Representation = "Outline"
    outline.DiffuseColor = [0.18, 0.2, 0.23]

    solids = Threshold(Input=reader)
    solids.Scalars = ["CELLS", "solid_material_id"]
    solids.LowerThreshold = 1.0
    solids.UpperThreshold = float(maximum_identifier)
    solid_display = Show(solids, view)
    ColorBy(solid_display, ("CELLS", "solid_material_id"))
    solid_display.LookupTable = configure_categorical_colors(
        "solid_material_id", materials
    )

    patches = Threshold(Input=reader)
    patches.Scalars = ["CELLS", "boundary_patch_material_id"]
    patches.LowerThreshold = 1.0
    patches.UpperThreshold = float(maximum_identifier)
    patch_display = Show(patches, view)
    ColorBy(patch_display, ("CELLS", "boundary_patch_material_id"))
    patch_display.LookupTable = configure_categorical_colors(
        "boundary_patch_material_id", materials
    )
    patch_display.Opacity = 0.72

    # L'orientation reste oblique, le cadrage suit les dimensions du VTK.
    view.CameraPosition = [1.0, 1.0, 0.8]
    view.CameraFocalPoint = [0.0, 0.0, 0.0]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.ResetCamera()
    Render(view)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    SaveScreenshot(str(output_path), view, ImageResolution=[1400, 950])
    print(f"Apercu ecrit : {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
