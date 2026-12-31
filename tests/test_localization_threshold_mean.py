"""Exercise the native localization evaluator without loading language models."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "dvc_eval/eval_dvc.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))
DEFINITIONS = [
    node for node in TREE.body
    if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    and node.name in {"ANETcaptions", "eval_dvc"}
]
assert {node.name for node in DEFINITIONS} == {"ANETcaptions", "eval_dvc"}
NATIVE = {"json": json, "np": np, "Set": set}
# Execute the actual class and entry point; only unused language imports are
# excluded. The test calls no captions, learned weights or surrogate scorer.
exec(compile(ast.Module(DEFINITIONS, type_ignores=[]), str(SOURCE), "exec"), NATIVE)


TRUTH = [[0, 10], [20, 30]]
PREDICTIONS = [[0, 10], [20, 25], [40, 45]]


def supported_metrics(predicate):
    pairs = [(i, j) for i, p in enumerate(PREDICTIONS)
             for j, q in enumerate(TRUTH) if predicate(p, q)]
    precision = len({i for i, _ in pairs}) / len(PREDICTIONS)
    recall = len({j for _, j in pairs}) / len(TRUTH)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return dict(Recall=recall, Precision=precision, F1=f1)


def by_iou(tau):
    def match(a, b):
        intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
        return intersection / ((a[1]-a[0]) + (b[1]-b[0]) - intersection) > tau
    return supported_metrics(match)


class TestLocalizationThresholdMean(unittest.TestCase):
    def run_eval(self, tious, distances):
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / "truth.json"
            gt.write_text(json.dumps({"toy": {"timestamps": TRUTH, "sentences": ["a", "b"]}}))
            submission = {"results": {
                "toy": [{"timestamp": segment, "sentence": "x"} for segment in PREDICTIONS]
            }}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ResourceWarning)
                return NATIVE["eval_dvc"](
                    submission, [str(gt)], tious=tious, distances=distances, no_lang_eval=True
                )

    def check_thresholds(self, tious, distances):
        try:
            score = self.run_eval(tious, distances)
        except IndexError as exc:
            self.fail(f"Valid tIoU set must not index outside localization scores: {exc}")
        tables = [by_iou(tau) for tau in tious]
        for metric in ("Precision", "Recall", "F1"):
            with self.subTest(metric=metric):
                self.assertAlmostEqual(score[metric], sum(t[metric] for t in tables) / len(tious))
                for tau, values in zip(tious, tables):
                    self.assertAlmostEqual(score[f"{metric}@{tau}"], values[metric])
                for d in distances:
                    nav = supported_metrics(lambda a, b: abs(a[0] - b[0]) < d)
                    self.assertAlmostEqual(score[f"{metric}@{d}s"], nav[metric])

    def test_two_thresholds_do_not_mix_navigation(self):
        self.check_thresholds([.25, .75], [1, 3])

    def test_three_thresholds_do_not_mix_navigation(self):
        self.check_thresholds([.25, .75, .98], [1])

    def test_more_than_four_thresholds_all_contribute(self):
        self.check_thresholds([.1, .2, .3, .4, .75, .98], [1, 3])

    def test_one_threshold_without_navigation_is_valid(self):
        self.check_thresholds([.75], [])

    def test_default_four_threshold_result_unchanged(self):
        self.check_thresholds([.3, .5, .7, .9], [1, 3, 5, 10, 30, 60])

    def test_empty_localization_thresholds_remain_rejected(self):
        with self.assertRaisesRegex(OSError, "valid tIoU"):
            self.run_eval([], [1])


if __name__ == "__main__":
    unittest.main()
