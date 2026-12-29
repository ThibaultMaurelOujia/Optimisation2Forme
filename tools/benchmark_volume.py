#!/usr/bin/env python3
"""Mesure comparative CFD CPU/CUDA sur quatre maillages du NACA 0012."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "meshes" / "naca2412_multiblock.geo"
FACTORS = (0.5, 1, 2, 4)
FIELDS = (
    "cells", "layers", "threads", "steps", "cpu_seconds", "cuda_seconds",
    "cpu_total_seconds", "cuda_total_seconds", "max_scaled_error",
    "cpu_cl", "cuda_cl", "cpu_cd", "cuda_cd", "cpu_time", "cuda_time",
)


def executable(specified, name, folders, option):
    if specified:
        candidates = [Path(specified).expanduser()]
    else:
        suffix = ".exe" if os.name == "nt" else ""
        candidates = [p / (name + suffix) for p in folders]
        installed = shutil.which(name)
        if installed:
            candidates.append(Path(installed))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise ValueError(f"{name} introuvable. Préciser le chemin avec {option}.")


def capture(args, directory, environment):
    result = subprocess.run(
        [str(arg) for arg in args], cwd=directory, env=environment,
        capture_output=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout)[-2000:].strip()
        raise RuntimeError(f"{args[0]} a renvoyé {result.returncode}. {detail}")
    return result.stdout


def validate(data, factor, args):
    if not isinstance(data, dict):
        raise ValueError("Le solveur doit renvoyer un objet JSON.")
    for key in FIELDS:
        if type(data.get(key)) not in (int, float) or not math.isfinite(data[key]):
            raise ValueError(f"Champ manquant, non numérique ou non fini dans le JSON ({key}).")
    # Les huit blocs de la géométrie de référence sont recombinés en quads.
    expected = dict(cells=int(10176 * factor**2), layers=1, threads=args.threads, steps=args.steps)
    for key, value in expected.items():
        if data[key] != value:
            raise ValueError(f"{key} vaut {data[key]}, valeur attendue {value}.")
    for backend in ("cpu", "cuda"):
        if not (0 < data[f"{backend}_seconds"] <= data[f"{backend}_total_seconds"]):
            raise ValueError(f"Chronométrage {backend} incohérent.")
        if data[f"{backend}_time"] <= 0:
            raise ValueError(f"Temps physique {backend} non positif.")
    if data["max_scaled_error"] < 0:
        raise ValueError("Erreur maximale négative.")
    return (
        data["max_scaled_error"] <= args.tolerance
        and math.isclose(data["cpu_time"], data["cuda_time"], rel_tol=args.tolerance)
        and all(
            math.isclose(data[f"cpu_{field}"], data[f"cuda_{field}"],
                         rel_tol=args.tolerance, abs_tol=args.tolerance)
            for field in ("cl", "cd")
        )
    )


def describe(rows, field, label):
    winners = [str(row["cells"]) for row in rows if row[field] > 1]
    if not winners:
        return f"{label} — aucun avantage CUDA mesuré aux résolutions testées."
    first = next(i for i, row in enumerate(rows) if row[field] > 1)
    if not first:
        note = "Avantage dès le plus petit maillage mesuré."
    else:
        note = (f"Premier basculement observé entre {rows[first - 1]['cells']} "
                f"et {rows[first]['cells']} cellules.")
    if any(row[field] <= 1 for row in rows[first:]):
        note += " L'avantage ne se maintient pas sur toutes les tailles supérieures."
    return f"{label} — CUDA plus rapide à {', '.join(winners)} cellules. {note}"


def benchmark(args):
    build = ROOT / "build"
    solver = executable(
        args.solver, "pde_flow3d",
        [path for mode in ("cuda", "cuda-release", "release")
         for path in (build / mode, build / mode / "Release")], "--solver",
    )
    gmsh = executable(args.gmsh, "gmsh", sorted((build / "tools").glob("gmsh-*")), "--gmsh")
    if not GEO.is_file():
        raise ValueError(f"Géométrie introuvable ({GEO}).")

    base = args.output.expanduser().resolve() if args.output else Path(tempfile.gettempdir()).resolve()
    if base == ROOT or ROOT in base.parents:
        raise ValueError("Choisir un dossier de résultats hors du dépôt avec --output.")
    base.mkdir(exist_ok=True, parents=True)
    directory = Path(tempfile.mkdtemp(prefix="pde-volume-", dir=base))
    print(f"Résultats dans {directory}", flush=True)
    print(f"Solveur {solver}\nGmsh {gmsh}", flush=True)
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
    rows = []
    summaries = []
    columns = ["resolution_factor", "repeat", *FIELDS, "speedup", "total_speedup", "consistent"]
    with (directory / "results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for factor in FACTORS:
            mesh = directory / f"naca0012-r{factor}.msh"
            capture([
                gmsh, "-2", GEO, "-v", "2", "-setnumber", "maximum_camber", "0",
                "-setnumber", "angle_degrees", "0", "-setnumber", "thickness_ratio", "0.12",
                "-setnumber", "resolution_factor", factor, "-setnumber", "Mesh.Binary", "0",
                "-nt", "1", "-format", "msh41", "-o", mesh, "-nopopup",
            ], directory, environment)
            if not mesh.is_file() or mesh.stat().st_size == 0:
                raise RuntimeError(f"Gmsh n'a pas produit le maillage attendu ({mesh}).")

            raw = capture([
                solver, "--mesh", mesh, "--layers", "1", "--mach", "0.3",
                "--threads", args.threads, "--steps", args.steps, "--backend", "compare",
                "--repeat", args.repeat,
            ], directory, environment)
            mesh.with_suffix(".json").write_text(raw, encoding="utf-8")
            data = json.loads(raw)
            consistent = validate(data, factor, args)
            row = {key: data[key] for key in FIELDS}
            row.update(
                resolution_factor=factor, repeat=args.repeat, consistent=consistent,
                speedup=data["cpu_seconds"] / data["cuda_seconds"],
                total_speedup=data["cpu_total_seconds"] / data["cuda_total_seconds"],
            )
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            summary = (
                f"{row['cells']:6d} cellules  "
                f"boucle CPU {row['cpu_seconds']:.6g} s, CUDA {row['cuda_seconds']:.6g} s "
                f"(×{row['speedup']:.3f})  "
                f"total CPU {row['cpu_total_seconds']:.6g} s, CUDA {row['cuda_total_seconds']:.6g} s "
                f"(×{row['total_speedup']:.3f})  "
                f"écart {row['max_scaled_error']:.3g}"
            )
            if not consistent:
                summary += "  HORS TOLÉRANCE"
            summaries.append(summary)
            print(summary, flush=True)

    passed = all(row["consistent"] for row in rows)
    conclusions = (
        [describe(rows, "speedup", "Boucle"), describe(rows, "total_speedup", "Total")]
        if passed else ["Écarts numériques hors tolérance. Aucun seuil de performance retenu."]
    )
    description = [
        f"NACA 0012, 0°, Mach 0,3, une couche, {args.threads} threads, "
        f"{args.steps} pas, {args.repeat} répétitions, tolérance {args.tolerance:g}.",
        f"Solveur {solver}", f"Gmsh {gmsh}", *summaries, *conclusions,
    ]
    (directory / "summary.txt").write_text("\n".join(description) + "\n", encoding="utf-8")
    print(*conclusions, sep="\n")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", help="chemin du binaire pde_flow3d compilé avec CUDA")
    parser.add_argument("--gmsh", help="chemin du binaire Gmsh")
    parser.add_argument("--output", type=Path, help="dossier parent hors dépôt (défaut système)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    args = parser.parse_args()
    if min(args.threads, args.steps, args.repeat) <= 0 or not 0 < args.tolerance < 1:
        parser.error("Choisir des entiers positifs et une tolérance strictement entre 0 et 1.")
    try:
        return benchmark(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Campagne interrompue. {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
