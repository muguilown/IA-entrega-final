import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("Aprendizado_supervisionado", "tsp_metaheuristicas", "MinMax")]

from main import split_data, synthetic_data, run_experiment
from MinMax import melhor_jogada
from aco import aco
from tabu import busca_tabu
from simulated_annealing import simulated_annealing
from tsp_utils import calcular_custo_rota


class PortfolioTests(unittest.TestCase):
    def test_disjoint_stratified_split(self):
        X, y = synthetic_data()
        train, val, test, yt, yv, ys = split_data(X, y)
        self.assertEqual((len(train), len(val), len(test)), (600, 200, 200))
        self.assertFalse(set(train.index) & set(val.index))
        self.assertFalse(set(train.index) & set(test.index))
        self.assertFalse(set(val.index) & set(test.index))
        for labels in (yt, yv, ys):
            self.assertAlmostEqual(labels.mean(), y.mean(), delta=0.02)

    def test_experiment_writes_holdout_report(self):
        X, y = synthetic_data()
        models = {"baseline": DummyClassifier(strategy="most_frequent"),
                  "logistic": LogisticRegression(max_iter=200)}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = run_experiment(X, y, models, output, "synthetic")
            self.assertIn(report["selected_model"], models)
            self.assertEqual(report["split_sizes"]["test"], 200)
            self.assertTrue((output / "validation_scores.csv").is_file())
            stored = json.loads((output / "test_report.json").read_text())
            self.assertIn("F1 Macro", stored["test_metrics"])

    def test_minimax(self):
        board = ["O"] + [" "] * 8
        before = board.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(melhor_jogada(board), 4)
        self.assertEqual(board, before)

    def test_tsp_algorithms(self):
        d = np.array([[0, 1, 2, 1], [1, 0, 1, 2],
                      [2, 1, 0, 1], [1, 2, 1, 0]], dtype=float)
        for fn, options in [(aco, {"numero_formigas": 5, "numero_iteracoes": 10}),
                            (busca_tabu, {"numero_iteracoes": 10, "numero_vizinhos": 10}),
                            (simulated_annealing, {"numero_iteracoes": 30})]:
            with self.subTest(algorithm=fn.__name__):
                random.seed(42)
                np.random.seed(42)
                with contextlib.redirect_stdout(io.StringIO()):
                    route, cost, history, _ = fn(d, **options)
                self.assertEqual(sorted(route), list(range(4)))
                self.assertEqual(cost, calcular_custo_rota(route, d))
                self.assertEqual(cost, 4)
                self.assertTrue(all(a >= b for a, b in zip(history, history[1:])))


if __name__ == "__main__":
    unittest.main()
