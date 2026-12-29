#!/usr/bin/env python3
"""Suit un dossier d'optimisation libre sans lancer de calcul ni modifier les CSV."""

import argparse
import csv
from math import ceil, floor, isfinite, log10
from pathlib import Path
import tkinter as tk


INK, MUTED, GRID = "#102c40", "#496478", "#dce6ed"
GREEN, ORANGE, GRAY = "#00796c", "#b65116", "#697d8b"
CONTROL = "#164775"
BACKENDS = {
    "cpu": "CFD 2D sur CPU",
    "volume-cpu": "CFD monocouche sur CPU",
    "cuda": "CFD monocouche sur GPU (CUDA)",
    "resident": "CFD, géométrie et L-BFGS sur GPU",
}
STATUS = {
    "converged": "CONVERGÉ",
    "converged_projected_gradient": "CONVERGÉ",
    "maximum_iterations": "LIMITE D’ITÉRATIONS",
    "maximum_evaluations": "LIMITE D’ÉVALUATIONS",
    "line_search_failed": "ÉCHEC DE LA RECHERCHE DE PAS",
    "stagnated_step": "PAS STAGNANT",
    "non_converged": "NON CONVERGÉ",
    "failed": "ÉCHEC DU CALCUL",
    "interrupted": "CALCUL INTERROMPU",
    "error": "ERREUR",
}


def number(text):
    value = float(text)
    if not isfinite(value):
        raise ValueError("Nombre non fini")
    return value


def fr(value, spec=".5f"):
    return format(value, spec).replace(".", ",")


def count(n):
    return f"{n:,}".replace(",", " ")


def records(path, convert, *, final=False):
    """Ne pas interpréter le dernier champ d'une ligne encore en écriture."""
    data = path.read_bytes()
    if data and not final and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
    lines = data.decode("utf-8-sig", errors="replace").splitlines()
    for row in csv.DictReader(lines):
        try:
            yield convert(row)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue


def accepted(row):
    return (int(row["iteration"]), int(row["evaluation"]), number(row["objective"]),
            number(row["cl"]), number(row["cd"]))


def sample(row):
    residual = number(row["residual_maximum"])
    if residual < 0:
        raise ValueError("Résidu négatif")
    return int(row["evaluation"]), int(row["step"]), residual, number(row["cl"]), number(row["cd"])


class Run:
    """Les évaluations numérotent les essais. Seul accepted.csv valide une forme."""

    def __init__(self, directory):
        self.directory = directory
        self.files = {}
        self.shapes = []
        self.series = {}
        self.status = ""
        self.current = None
        self.backend = ""

    def read(self, name, convert, *, final=False):
        path = self.directory / name
        previous, rows = self.files.get(name, (None, []))
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size, final)
            if stamp != previous:
                rows = list(records(path, convert, final=final))
                self.files[name] = stamp, rows
        except (OSError, csv.Error):
            pass  # Fichier absent ou temporairement verrouillé par le producteur.
        return rows

    def refresh(self):
        if not self.backend:
            try:
                mode = (self.directory / "backend.txt").read_text(encoding="utf-8").strip()
                self.backend = BACKENDS.get(mode, "")
                adjoint = (self.directory / "adjoint_backend.txt").read_text(encoding="utf-8").strip()
                if self.backend and adjoint in ("cpu", "cuda"):
                    self.backend += "   ·   Adjoint sur " + ("GPU" if adjoint == "cuda" else "CPU")
            except OSError:
                pass  # Démarrage en cours ou calcul antérieur sans marqueur.
        result = self.read("result.csv", lambda r: r["status"].strip(), final=True)
        self.status = result[-1] if result else ""
        if not self.status and self.directory.name == "run":
            try:
                marker = (self.directory.parent / "stop.txt").read_text(encoding="utf-8").strip()
                if marker in STATUS:
                    self.status = marker
            except OSError:
                pass
        done = bool(self.status)
        rows = self.read("accepted.csv", accepted, final=done)
        self.shapes = sorted({row[0]: row for row in rows}.values())
        rows = self.read("progress.csv", sample, final=done)
        self.series = {}
        for evaluation, *point in rows:
            self.series.setdefault(evaluation, []).append(point)
        ids = set(self.series) | {row[1] for row in self.shapes}
        try:
            for path in self.directory.glob("evaluation_*_contour.csv"):
                name = path.stem.split("_")
                if len(name) == 3 and name[1].isdigit():
                    ids.add(int(name[1]))
        except OSError:
            pass
        self.current = max(ids, default=None)

    def coordinates(self, evaluation, kind):
        if evaluation is None:
            return []
        return self.read(f"evaluation_{evaluation:06d}_{kind}.csv",
                         lambda r: (number(r["x"]), number(r["y"])),
                         final=bool(self.status))

    def contour(self, evaluation):
        points = self.coordinates(evaluation, "contour")
        return points if len(points) >= 3 else []

    def controls(self, evaluation):
        # Stations de Greville sur le contour déformé, extrados puis intrados.
        # Les anciens dossiers sans export restent affichables sans repères.
        points = self.coordinates(evaluation, "controls")
        return points if len(points) >= 6 and len(points) % 2 == 0 else []


class Viewer:
    def __init__(self, window, directory, tolerance):
        self.window, self.run = window, Run(directory)
        self.tolerance, self.index = tolerance, None
        window.title(f"Optimisation de forme libre   ·   {directory.name}")
        window.geometry("980x665")
        window.minsize(800, 600)
        bar = tk.Frame(window, bg="#edf4f6")
        bar.pack(side="bottom", fill="x")
        self.counter = tk.Label(bar, font=("Segoe UI", -14, "bold"), fg=INK, bg="#edf4f6")
        self.counter.pack(side="left", padx=25, pady=14)

        def button(text, step):
            widget = tk.Button(bar, text=text, command=lambda: self.change(step), relief="flat",
                               padx=14, pady=5, font=("Segoe UI", -14), fg=INK, bg="white")
            widget.pack(side="right", padx=6, pady=9)
            return widget

        self.follow = button("Suivi actif", 0)
        self.next = button("Suivante  ›", 1)
        self.back = button("‹  Précédente", -1)
        self.canvas = tk.Canvas(window, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.paint())
        window.bind("<Left>", lambda _: self.change(-1))
        window.bind("<Right>", lambda _: self.change(1))
        window.bind("<End>", lambda _: self.change(0))
        self.tick()

    def tick(self):
        self.run.refresh()
        self.paint()
        self.window.after(1200, self.tick)

    def change(self, step):
        last = len(self.run.shapes) - 1
        index = last if self.index is None else self.index
        self.index = max(0, min(last, index + step)) if step and last >= 0 else None
        self.paint()

    def label(self, x, y, text, color=INK, size=14, bold=False, anchor="w"):
        self.canvas.create_text(x, y, text=text, fill=color, anchor=anchor,
                                font=("Segoe UI", -size, "bold" if bold else "normal"))

    def profiles(self, width, bottom, initial, chosen, trial, controls=()):
        curves = (initial, chosen, trial)
        all_points = initial + chosen + trial
        if not all_points:
            self.label(width / 2, (bottom + 140) / 2, "En attente du contour…", MUTED, anchor="center")
            return
        xs, ys = zip(*all_points)
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        scale = min((width - 100) / max(max(xs) - min(xs), 1e-12),
                    (bottom - 158) / max(max(ys) - min(ys), 1e-12))
        ox, oy = width / 2, (bottom + 140) / 2

        def project(points):
            return [(ox + (x - cx) * scale, oy - (y - cy) * scale) for x, y in points]

        c = self.canvas
        if initial:
            x, y = project(initial)[0]
            c.create_line(x - 12, y, width - 36, y, fill=GRID, dash=(3, 5))
        if chosen:
            c.create_polygon(project(chosen), fill="#d8f1ec", outline=GREEN, width=2)
        for i, (curve, text, color) in enumerate(zip(
                curves, ("Profil initial", "Forme retenue", "Essai en cours"), (GRAY, GREEN, ORANGE))):
            if not curve:
                continue
            dash = (6, 4) if i == 0 else (3, 3) if i == 2 else ()
            if i != 1:
                c.create_line(project(curve + [curve[0]]), width=2, fill=color, dash=dash)
            x = (30, 205, width - 185)[i]
            c.create_line(x, bottom, x + 36, bottom, fill=color, width=2, dash=dash)
            self.label(x + 46, bottom, text, color, 14, True)

        # Les points suivent la forme sélectionnée, même pendant un essai.
        if controls:
            radius = min(3.5, max(2, (width - 100) / (2 * len(controls))))
            for x, y in project(controls):
                c.create_oval(x - radius, y - radius, x + radius, y + radius,
                              fill=CONTROL, outline="white" if radius > 2.5 else "")
            c.create_oval(397, bottom - 4, 405, bottom + 4, fill=CONTROL, outline="")
            self.label(417, bottom, f"{count(len(controls))} points de contrôle", CONTROL, 14, True)

    def residuals(self, width, top, evaluation, trial):
        c, label = self.canvas, self.label
        points = self.run.series.get(evaluation, [])
        c.create_line(28, top, width - 28, top, fill=GRID)
        if not points:
            msg = "Aucun échantillon de résidu" if self.run.status else "En attente des résidus…"
            prefix = f"Évaluation {evaluation}    ·    " if evaluation is not None else ""
            label(30, top + 32, prefix + msg, MUTED)
            return
        step, residual, cl, cd = points[-1]
        color = ORANGE if trial else GREEN
        label(30, top + 30, f"Évaluation {evaluation}    ·    {count(step)} pas CFD", INK, 16, True)
        label(width - 30, top + 30,
              f"CL  {fr(cl)}     CD  {fr(cd)}     Résidu  {fr(residual, '.2e')}", MUTED, anchor="e")
        left, right, base, height = 87, width - 42, top + 58, 103
        threshold = log10(self.tolerance)
        logs = [log10(p[1]) if p[1] > 0 else threshold - 2 for p in points]
        low, high = floor(min(threshold - 1, *logs)), ceil(max(threshold + 1, *logs))

        def vertical(value):
            return base + height * (high - value) / (high - low)

        for level in (high, low, threshold):
            y = vertical(level)
            if level != threshold and abs(y - vertical(threshold)) < 15:
                continue
            shade = GREEN if level == threshold else MUTED
            c.create_line(left, y, right, y, fill=GREEN if level == threshold else GRID, dash=(4, 4))
            mark = fr(self.tolerance, ".2g") if level == threshold else f"1e{level}"
            label(left - 8, y, mark, shade, 12, anchor="e")
        line = [(left + (right - left) * p[0] / max(1, step), vertical(v))
                for p, v in zip(points, logs)]
        if len(line) > 1:
            c.create_line(line, width=2, fill=color)
        x, y = line[-1]
        c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")
        label(left, base + height + 24, "Résidu maximal en échelle logarithmique", MUTED, 13)
        label(right, base + height + 24, f"Seuil  {fr(self.tolerance, '.3g')}", GREEN, 13, anchor="e")

    def paint(self):
        c, run, label = self.canvas, self.run, self.label
        width, height = c.winfo_width(), c.winfo_height()
        if width < 500 or height < 400:
            return
        c.delete("all")
        shapes = run.shapes
        last = len(shapes) - 1
        pos = last if self.index is None else min(self.index, last)
        selected = shapes[pos] if shapes else None
        initial = shapes[0][1] if shapes and shapes[0][0] == 0 else 1
        chosen = selected[1] if selected else initial
        evaluation = chosen if self.index is not None or (run.status and selected) else run.current
        trial = not run.status and evaluation is not None and evaluation not in (initial, chosen)
        status = STATUS.get(run.status, run.status.upper().replace("_", " "))
        tag = status or ("EN COURS" if evaluation is not None else "EN ATTENTE")
        label(28, 31, "Optimisation de forme libre", INK, 22, True)
        label(width - 28, 31, tag, GREEN if not status or status == "CONVERGÉ" else ORANGE,
              14, True, "e")
        mode = "Historique" if self.index is not None else ("Résultats" if run.status else "Suivi en direct")
        label(29, 61, f"{mode}   ·   {run.backend}" if run.backend else mode, MUTED)
        total = sum(row[0] != 0 for row in shapes)
        label(width - 28, 61, f"Dernière évaluation   {run.current or '—'}", MUTED, anchor="e")
        c.create_line(28, 84, width - 28, 84, fill=GRID)
        title = f"Forme acceptée {selected[0]}" if selected and selected[0] else "Profil initial"
        label(29, 111, title, GREEN if chosen != initial else GRAY, 17, True)
        if selected:
            _, n, objective, cl, cd = selected
            label(width - 28, 111,
                  f"Éval. {n}     J  {fr(objective, '.6g')}     CL  {fr(cl)}     CD  {fr(cd)}",
                  INK, 14, False, "e")
        retained = run.contour(chosen)
        self.profiles(width, height - 232, run.contour(initial),
                      retained if chosen != initial else [],
                      run.contour(evaluation) if trial else [],
                      run.controls(chosen) if retained else [])
        self.residuals(width, height - 210, evaluation, trial)
        suffix = "s" if total > 1 else ""
        self.counter.configure(text=f"{total} forme{suffix} acceptée{suffix}")
        self.back.configure(state="normal" if pos > 0 else "disabled")
        self.next.configure(state="normal" if pos < last else "disabled")
        self.follow.configure(text=("Dernière forme" if run.status else
                                    "Suivi actif" if self.index is None else "Revenir au direct"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="dossier de travail du solveur")
    parser.add_argument("--residual-tolerance", type=number, default=1e-6, help="seuil du résidu")
    args = parser.parse_args()
    if args.residual_tolerance <= 0:
        parser.error("Le seuil du résidu doit être strictement positif.")
    window = tk.Tk()
    Viewer(window, args.directory.resolve(), args.residual_tolerance)
    window.mainloop()


if __name__ == "__main__":
    main()
