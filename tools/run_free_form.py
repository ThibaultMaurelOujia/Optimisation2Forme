#!/usr/bin/env python3
"""Cas NACA 0012 à 0°, Mach 0,3. Lancement du solveur et du suivi en direct."""

import argparse
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "volume-cpu", "cuda"), default="cpu",
                        help="CFD plane sur CPU (défaut) ou monocouche sur CPU ou CUDA")
    parser.add_argument("--adjoint-backend", choices=("cpu", "cuda"), default="cpu",
                        help="système adjoint sur CPU (défaut) ou CUDA avec la CFD CUDA")
    parser.add_argument("--gradient-method", choices=("adjoint", "finite-difference"),
                        default="adjoint", help="méthode de gradient (défaut adjoint)")
    parser.add_argument("--resolution", type=float, default=0.5,
                        help="facteur Gmsh de 0.5 à 4 par pas de 0.5 (défaut 0.5)")
    parser.add_argument("--max-steps", type=int, default=160000,
                        help="pas CFD maximum par évaluation (défaut 160000)")
    parser.add_argument("--cfl", type=float, default=0.83, help="CFL stationnaire (défaut 0.83)")
    parser.add_argument("--no-viewer", action="store_true", help="calcul sans fenêtre de suivi")
    parser.add_argument("--controls", type=int, default=10, help="contrôles par côté (3 à 24)")
    parser.add_argument("--threads", type=int, default=8, help="threads OpenMP (0 automatique)")
    parser.add_argument("--iterations", type=int, default=20, help="limite des itérations L-BFGS")
    parser.add_argument("--dry-run", action="store_true", help="afficher les paramètres sans calcul")
    args = parser.parse_args()
    if args.adjoint_backend == "cuda" and (args.backend != "cuda" or args.gradient_method != "adjoint"):
        parser.error("--adjoint-backend cuda exige --backend cuda et --gradient-method adjoint")
    if not 3 <= args.controls <= 24 or args.threads < 0 or args.iterations < 1:
        parser.error("contrôles, threads ou limite d'itérations invalides")
    if not 0.5 <= args.resolution <= 4 or not (2 * args.resolution).is_integer():
        parser.error("--resolution doit aller de 0.5 à 4 par pas de 0.5")
    if args.max_steps < 1 or not isfinite(args.cfl) or args.cfl <= 0:
        parser.error("--max-steps et --cfl doivent être strictement positifs et finis")
    if args.backend != "cpu" and (args.cfl > 1 or args.max_steps >= 2**32 - 1):
        parser.error("en monocouche, --cfl doit être au plus 1 et --max-steps au plus 4294967294")
    tools = Path(__file__).resolve().parent
    root = tools.parent
    preset = "cuda" if args.backend == "cuda" else "release"
    solver = root / "build" / preset / ("pde_optimize_naca.exe" if os.name == "nt" else "pde_optimize_naca")
    if not solver.is_file():
        parser.error(f"compiler d'abord avec cmake --workflow --preset {preset}")
    command = [
        str(solver), "--geometry", str(root / "meshes" / "naca2412_multiblock.geo"),
        "--backend", args.backend, "--adjoint-backend", args.adjoint_backend,
        "--free-form", str(args.controls), "--max-displacement", "0.02",
        "--gradient-method", args.gradient_method, "--fd-step", "0.002", "--threads", str(args.threads),
        "--initial-m", "0", "--initial-p", "0.4", "--initial-t", "0.12",
        "--angle-of-attack", "0", "--mach", "0.3", "--viscosity", "1.8e-5",
        "--resolution", str(args.resolution), "--target-lift", "0.2", "--lift-weight", "10",
        "--cfl", str(args.cfl), "--max-steps", str(args.max_steps), "--sample-every", "100", "--window", "3",
        "--residual-tolerance", "1e-6", "--load-tolerance", "1e-4",
        "--max-iterations", str(args.iterations),
    ]
    if args.dry_run:
        print(*command)
        return 0
    # L'optimiseur crée lui-même son dossier, exclusivement sous la racine
    # temporaire du système. Le parent unique isole les calculs concurrents.
    directory = Path(tempfile.mkdtemp(prefix="pde-free-")) / "run"
    print(f"Dossier des résultats  {directory}", flush=True)
    if not args.no_viewer:
        viewer = tools / "view_free_form.py"
        subprocess.Popen([sys.executable, str(viewer), str(directory)])
    try:
        code = subprocess.run(command + ["--work-directory", str(directory)], check=False).returncode
    except KeyboardInterrupt:
        code = 130
    if not (directory / "result.csv").is_file():
        status = {2: "maximum_evaluations", 130: "interrupted"}.get(code, "error")
        (directory.parent / "stop.txt").write_text(status, encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
