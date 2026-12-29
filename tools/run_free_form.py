#!/usr/bin/env python3
"""Cas NACA 0012 à 0°, Mach 0,3. Lancement du solveur et du suivi en direct."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=int, default=10, help="contrôles par côté (3 à 24)")
    parser.add_argument("--threads", type=int, default=8, help="threads OpenMP (0 automatique)")
    parser.add_argument("--iterations", type=int, default=20, help="limite des itérations L-BFGS")
    parser.add_argument("--dry-run", action="store_true", help="afficher les paramètres sans calcul")
    args = parser.parse_args()
    if not 3 <= args.controls <= 24 or args.threads < 0 or args.iterations < 1:
        parser.error("contrôles, threads ou limite d'itérations invalides")
    tools = Path(__file__).resolve().parent
    root = tools.parent
    solver = root / "build" / "release" / ("pde_optimize_naca.exe" if os.name == "nt" else "pde_optimize_naca")
    if not solver.is_file():
        parser.error("compiler d'abord avec cmake --workflow --preset release")
    command = [
        str(solver), "--geometry", str(root / "meshes" / "naca2412_multiblock.geo"),
        "--free-form", str(args.controls), "--max-displacement", "0.02",
        "--gradient-method", "adjoint", "--fd-step", "0.002", "--threads", str(args.threads),
        "--initial-m", "0", "--initial-p", "0.4", "--initial-t", "0.12",
        "--angle-of-attack", "0", "--mach", "0.3", "--viscosity", "1.8e-5",
        "--resolution", "0.5", "--target-lift", "0.2", "--lift-weight", "10",
        "--cfl", "0.83", "--max-steps", "160000", "--sample-every", "100", "--window", "3",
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
