import csv
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src.driams import split_groups, study_split
from src.evaluation import evaluate, paired_bootstrap, ranked_ap
from src.prepare import match_rows
from src.study import evaluate_drug, summary, train_drug


class StudyTests(unittest.TestCase):
    def test_cohort_join(self):
        csv_text = ("code,species,Ciprofloxacin,Ceftriaxone,Gentamicin\n"
                    "a,s1,R,I,S\nb,s2,S,R,S\nc,s3,,R,R\n")
        rows, coverage = match_rows(csv.DictReader(io.StringIO(csv_text)),
                                    ["c.txt", "a.txt"], "B", "2018")
        self.assertEqual([r["code"] for r in rows], ["c", "a"])
        self.assertEqual(coverage["missing_spectrum"], 1)
        with self.assertRaises(ValueError):
            match_rows(csv.DictReader(io.StringIO(csv_text)), ["z.txt"], "B", "2018")

    def test_pilot_preserved_and_site_overlap_excluded(self):
        rows = [{"patient_no": str(i), "site": "A", "year": "2015" if i < 30 else "2017"}
                for i in range(50)] + [{"site": "B", "year": "2018"}] * 3
        x = np.arange(53)[:, None]
        rows[31]["patient_no"] = "3"
        x[32] = x[31]
        x[50] = x[0]
        x[52] = x[51]
        groups, split = study_split(rows, x)
        np.testing.assert_array_equal(split[:30], split_groups(rows[:30], x[:30])[1])
        self.assertEqual(groups[3], groups[32])
        self.assertEqual(split[3], split[32])
        self.assertEqual(split[50], "overlap")
        self.assertEqual(groups[51], groups[52])
        self.assertEqual(set(split[51:]), {"external"})

    def test_weighted_ap_handles_ties_and_zero_weights(self):
        y = np.array([1, 1, 0, 1, 0, 0])
        scores = np.array([.9, .7, .7, .3, .3, .1])
        weights = np.array([0, 2, 1, 4, 0, 3])
        reference = average_precision_score(np.repeat(y, weights), np.repeat(scores, weights))
        self.assertAlmostEqual(ranked_ap(y, scores)(weights), reference)

    def test_paired_group_resampling_matches_explicit_draws(self):
        y = np.array([1, 1, 0, 0, 1])
        groups = np.array([2, 2, 5, 9, 9])
        scores = {"a": np.array([[.5, .5, .6, .7, .4]]),
                  "b": np.array([[.3, .9, .1, .5, .4], [.9, .8, .2, .3, .4]])}
        rng = np.random.default_rng(42)
        diffs = []
        for _ in range(50):
            draw = rng.choice(np.unique(groups), 3)
            ids = np.concatenate([np.flatnonzero(groups == g) for g in draw])
            if len(np.unique(y[ids])) == 2:
                a, b = [np.mean([average_precision_score(y[ids], run[ids]) for run in runs])
                        for runs in scores.values()]
                diffs.append(b - a)
        report = paired_bootstrap(y, groups, scores, repeats=50)
        self.assertEqual(report["valid"], len(diffs))
        self.assertLess(len(diffs), 50)
        np.testing.assert_allclose(report["ap_delta_ci95"]["b - a"],
                                   np.quantile(diffs, [.025, .975]))

    def test_empty_or_single_class(self):
        for y in (np.array([]), np.array([0, 0])):
            result = evaluate(y, np.arange(len(y)), {})
            self.assertEqual(result["status"], "unevaluable")
            self.assertEqual(result["n"], len(y))

    @patch("src.study.EPOCHS", 1)
    def test_study_smoke_without_test_targets_during_training(self):
        torch.set_num_threads(2)
        split = np.array(["train"] * 10 + ["validation"] * 4 + ["test"] * 4 + ["external"] * 4)
        held = np.arange(14, 22)
        rows = [{"species": "A", "drug": "RS"[i % 2]} for i in range(14)]
        rows += [{"species": "B"} for _ in held]
        x = np.random.default_rng(42).normal(size=(22, 6000)).astype("float32")
        _, preds = train_drug("drug", rows, x, split, held, "cpu")
        for i in held:
            rows[i]["drug"] = "RSI-"[i % 4]
        result = evaluate_drug(rows, np.arange(22), split, held, "drug", preds)
        for site in ("test", "external"):
            self.assertEqual(result[site]["n"], 2)
            self.assertEqual(result[site]["resistant"], 1)
        self.assertEqual(len(summary({"drug": result})), 8)


if __name__ == "__main__":
    unittest.main()
