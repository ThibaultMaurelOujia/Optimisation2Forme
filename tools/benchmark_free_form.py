#!/usr/bin/env python3
"""Comparer une optimisation complète du NACA 0012 par moteur, sans fenêtre.

Le temps inclut le lanceur, Gmsh, l'initialisation, toutes les CFD (essais
rejetés compris), les gradients et les sorties. Aucun état initial réutilisé.
"""
import argparse
import csv
import filecmp
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
MODES = {"cpu": ("volume-cpu", "cpu"), "hybrid": ("cuda", "cpu"), "resident": ("resident", "cuda")}
FIELDS = (
    "mode", "repeat", "resolution", "wall_resolution", "controls_per_side", "threads",
    "iteration_limit", "max_steps", "returncode", "status", "elapsed_s", "evaluations",
    "cfd_profiles", "cfd_steps", "accepted_iterations", "last_accepted_evaluation",
    "cl", "cd", "objective", "error", "directory",
)


def command(args, mode):
    backend, adjoint = MODES[mode]
    return [
        sys.executable, str(ROOT / "tools" / "run_free_form.py"), "--no-viewer",
        "--backend", backend, "--adjoint-backend", adjoint, "--gradient-method", "adjoint",
        "--resolution", str(args.resolution), "--wall-resolution", str(args.wall_resolution),
        "--controls", str(args.controls), "--threads", str(args.threads),
        "--iterations", str(args.iterations), "--max-steps", str(args.max_steps), "--cfl", "0.83",
    ]


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream, strict=True)


def read_run(path, row):
    """Compléter la ligne même en cas d'échec. Ne chronométrer aucune relecture."""
    result = next(rows(path / "result.csv"), {})
    stop = path.parent / "stop.txt"
    row["status"] = result.get("status") or (
        stop.read_text(encoding="utf-8").strip() if stop.is_file() else "missing_result"
    )
    # Chaque CFD recommence à zéro. Un essai rejeté avant le calcul ne
    # figure pas dans progress.csv et ne doit pas consommer de pas.
    steps = {}
    for sample in rows(path / "progress.csv"):
        ev, step = int(sample["evaluation"]), int(sample["step"])
        if step <= steps.get(ev, -1):
            raise ValueError(f"compteur CFD incohérent pour l'évaluation {ev}")
        steps[ev] = step
    row.update(cfd_profiles=len(steps), cfd_steps=sum(steps.values()), accepted_iterations=0)
    accepted = list(rows(path / "accepted.csv"))
    if accepted:
        last = accepted[-1]
        row.update(accepted_iterations=int(last["iteration"]),
                   last_accepted_evaluation=int(last["evaluation"]),
                   **{key: float(last[key]) for key in ("cl", "cd", "objective")})
    resident = row["mode"] == "resident"
    reports = list(rows(path / ("timings.csv" if resident else "evaluations.csv")))
    row["evaluations"] = len(reports)
    # Le solveur historique signale la limite d'itérations avec le code 3.
    # Ce code seul peut aussi correspondre à un échec de recherche de pas.
    status = row["status"]
    expected = 3 if status == "maximum_iterations" and not resident else 0
    if status not in {"maximum_iterations", "converged_projected_gradient"} or row["returncode"] != expected:
        raise ValueError(f"arrêt {status} (code {row['returncode']})")
    if len(accepted) < 2 or (status == "maximum_iterations"
                             and row["accepted_iterations"] != row["iteration_limit"]):
        raise ValueError("aucune itération complète ou limite différente")
    mode = tuple((path / name).read_text(encoding="utf-8").strip()
                 for name in ("backend.txt", "adjoint_backend.txt"))
    if mode != MODES[row["mode"]]:
        raise ValueError("moteurs différents de ceux demandés")
    totals = {int(r["evaluation"]): int(r["steps"]) for r in reports if int(r["steps"])}
    if steps != totals:
        raise ValueError("progress.csv et bilan des pas CFD en désaccord")

    # Comparer la trajectoire effectivement retenue, y compris les contrôles.
    records = rows(path / "controls.csv") if resident else reports
    designs = {int(r["evaluation"]): r for r in records}
    count = row["controls_per_side"]
    keys = ([f"v{i}" for i in range(2 * count)] if resident else
            [f"{side}_{i}_norm" for side in ("upper", "lower") for i in range(count)])
    trajectory = {}
    for i, record in enumerate(accepted):
        ev = int(record["evaluation"])
        if int(record["iteration"]) != i or ev not in steps or ev in trajectory:
            raise ValueError("historique des itérations incohérent")
        values = [float(record[k]) for k in ("objective", "cl", "cd")]
        values.extend(float(designs[ev][k]) for k in keys)
        if not all(map(math.isfinite, values)):
            raise ValueError("forme ou résultat non fini")
        trajectory[ev] = values
    return steps, trajectory


def measure(args, mode, repeat, folder):
    directory = folder / f"{mode}-{repeat:03d}"
    directory.mkdir()
    env = dict(os.environ, TMPDIR=str(directory), TEMP=str(directory), TMP=str(directory),
               OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE", PYTHONIOENCODING="utf-8")
    row = dict(mode=mode, repeat=repeat, resolution=args.resolution,
               wall_resolution=args.wall_resolution, controls_per_side=args.controls,
               threads=args.threads, iteration_limit=args.iterations, max_steps=args.max_steps,
               directory=str(directory), status="launch_error", error="")
    cmd = command(args, mode)
    print(f"{mode} — essai {repeat}/{args.repeats}, journal {directory / 'run.log'}", flush=True)
    data = None
    try:
        with (directory / "run.log").open("xb") as log:
            start = time.perf_counter()
            try:
                row["returncode"] = subprocess.run(
                    cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
                ).returncode
            except KeyboardInterrupt:
                row["returncode"] = 130
            finally:
                row["elapsed_s"] = time.perf_counter() - start
        runs = list(directory.glob("pde-free-*/run"))
        if len(runs) != 1:
            raise ValueError(f"dossier de calcul introuvable ou ambigu, voir {directory / 'run.log'}")
        row["directory"] = str(runs[0])
        data = read_run(runs[0], row)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        row["error"] = str(exc)
    if row.get("returncode") == 130:
        row.update(status="interrupted", error="interruption demandée")
    return row, data


def comparison_issue(reference, current, tolerance):
    first, (steps, history) = reference
    row, (other_steps, other_history) = current
    if any(first[k] != row[k] for k in ("status", "accepted_iterations", "evaluations")):
        return "arrêt ou nombre d'itérations ou d'essais différent"
    if steps != other_steps or list(history) != list(other_history):
        return "pas CFD ou liste des profils retenus différents"
    if not filecmp.cmp(Path(first["directory"]) / "reference.msh",
                       Path(row["directory"]) / "reference.msh", shallow=False):
        return "maillage de référence différent"
    for ev, values in history.items():
        if any(abs(a - b) > tolerance for a, b in zip(values, other_history[ev])):
            return f"écart de forme, de Cl, de Cd ou d'objectif supérieur à {tolerance:g} à l'essai {ev}"
    return ""


def benchmark(args):
    if args.dry_run:
        for mode in args.modes:
            print(f"{mode} × {args.repeats} —", subprocess.list2cmdline(command(args, mode)))
        return 0
    base = args.output.expanduser().resolve()
    if base == ROOT or ROOT in base.parents:
        raise ValueError("choisir un dossier de mesures hors dépôt")
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="pde-free-bench-", dir=base))
    print(f"Mesures dans {folder / 'results.csv'}", flush=True)
    runs = []
    with (folder / "results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for repeat in range(1, args.repeats + 1):
            for mode in args.modes:
                row, data = measure(args, mode, repeat, folder)
                writer.writerow(row)
                stream.flush()
                runs.append((row, data))
                print(f"{mode} — {row.get('elapsed_s', 0):.3f} s, {row['status']}, "
                      f"{row.get('cfd_steps', '?')} pas CFD. {row['error']}", flush=True)
                if row.get("returncode") == 130:
                    return 130

    # Aucun rapport de vitesses si le temps inclut des charges différentes,
    # une divergence numérique ou un échec, même sur une seule répétition.
    issue = "au moins un essai en échec" if any(r["error"] for r, _ in runs) else ""
    if not issue:
        for run in runs[1:]:
            issue = comparison_issue(runs[0], run, args.tolerance)
            if issue:
                break
    if issue:
        summary = f"Temps bruts uniquement. Comparaison non concluante, {issue}."
    else:
        medians = {mode: statistics.median(r["elapsed_s"] for r, _ in runs if r["mode"] == mode)
                   for mode in args.modes}
        lines = [f"{name} — temps total médian {t:.3f} s" for name, t in medians.items()]
        for i, mode in enumerate(args.modes):
            for other in args.modes[i + 1:]:
                lines.append(f"Temps {mode} / {other} = {medians[mode] / medians[other]:.3f}")
        summary = "\n".join(lines)
    print(summary)
    (folder / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    return 1 if issue else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES),
                        help="cpu monocouche, hybrid CFD CUDA avec adjoint CPU, resident CUDA")
    parser.add_argument("--resolution", type=float, default=1., help="résolution Gmsh (défaut 1)")
    parser.add_argument("--wall-resolution", type=float, help="résolution minimale du contour")
    parser.add_argument("--controls", type=int, default=25, help="contrôles par côté (défaut 25)")
    parser.add_argument("--threads", type=int, default=8, help="threads OpenMP (défaut 8)")
    parser.add_argument("--iterations", type=int, default=1, help="itérations L-BFGS (défaut 1)")
    parser.add_argument("--max-steps", type=int, default=160000, help="pas maximum par profil")
    parser.add_argument("--repeats", type=int, default=1, help="répétitions par moteur")
    parser.add_argument("--tolerance", type=float, default=1e-6,
                        help="écart absolu maximal de comparaison, indépendant des seuils CFD")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()),
                        help="dossier parent hors dépôt (défaut temporaire système)")
    parser.add_argument("--dry-run", action="store_true", help="afficher les commandes sans calcul")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes) or min(args.threads, args.repeats) < 1:
        parser.error("moteurs distincts et nombres de répétitions et threads positifs requis")
    if not (3 <= args.controls <= 100 and 1 <= args.iterations <= 200
            and 1 <= args.max_steps <= 10000000 and 0 < args.tolerance < 1):
        parser.error("paramètres hors domaine pour la comparaison")
    wall = args.resolution if args.wall_resolution is None else args.wall_resolution
    if not (.5 <= args.resolution <= wall <= 4 and (2 * args.resolution).is_integer()
            and (2 * wall).is_integer()):
        parser.error("résolutions de 0,5 à 4 par demi-pas, contour au moins aussi fin")
    args.wall_resolution = max(wall, math.ceil((args.controls + 1) / 30) / 2)
    try:
        return benchmark(args)
    except (OSError, ValueError) as error:
        print(f"Mesures interrompues. {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
