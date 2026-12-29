"""Vérification du suivi de forme sans ouvrir de fenêtre Tk."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from view_free_form import CONTROL, Run, Viewer


class ControlMarkers(unittest.TestCase):
    def test_retained_and_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "accepted.csv").write_text(
                "iteration,evaluation,objective,cl,cd\n0,1,1,0,1\n1,2,0.5,0,0.5\n")
            for i in (1, 2, 3):
                (root / f"evaluation_{i:06d}_contour.csv").write_text(
                    "x,y\n0,0\n0.5,0.05\n1,0\n0.5,-0.05\n0,0\n")

            view = Viewer.__new__(Viewer)
            view.run = Run(root)
            view.run.refresh()
            self.assertEqual(view.run.current, 3)
            self.assertEqual(view.run.controls(2), [])  # Dossier antérieur à cet export.
            view.index = None
            view.canvas = Mock()
            view.canvas.winfo_width.return_value = 800
            view.canvas.winfo_height.return_value = 550
            view.counter, view.back, view.next, view.follow = Mock(), Mock(), Mock(), Mock()
            for n in (10, 100):
                with self.subTest(controls_per_side=n):
                    stations = {}
                    for i in (1, 2, 3):
                        xs = [(j + i / 4) / n for j in range(n)]
                        stations[i] = [(x, sign * min(x, 1 - x) / 10)
                                       for sign in (1, -1) for x in xs]
                        (root / f"evaluation_{i:06d}_controls.csv").write_text(
                            "x,y\n" + "".join(f"{x},{y}\n" for x, y in stations[i]))
                    for index, evaluation in ((None, 2), (0, 1)):
                        view.index = index
                        view.canvas.reset_mock()
                        view.paint()
                        # Corde de 700 pixels, origine écran du profil en (50, 229).
                        markers = [call.args for call in view.canvas.create_oval.call_args_list
                                   if call.kwargs["fill"] == CONTROL and call.args[1] < 300]
                        self.assertEqual(len(markers), 2 * n)
                        for (left, top, right, bottom), (x, y) in zip(markers, stations[evaluation]):
                            self.assertAlmostEqual((left + right) / 2, 50 + 700 * x)
                            self.assertAlmostEqual((top + bottom) / 2, 229 - 700 * y)


if __name__ == "__main__":
    unittest.main()
