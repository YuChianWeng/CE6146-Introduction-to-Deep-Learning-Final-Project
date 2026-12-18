import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.driams import label, select, spectrum, split_groups
from src.models import species_scores
from src.pilot import compare


class PilotTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual([label(v) for v in [" r ", "S", "I", "", "-", "R(1), S(1)"]],
                         ["R", "S", "I", "missing", "missing", "unrecognised"])

    def test_grouped_split_and_transitive_duplicates(self):
        rows = [{"patient_no": str(i // 2)} for i in range(100)]
        x = np.arange(100, dtype=np.float32)[:, None]
        x[2] = x[0]
        x[4] = x[3]
        groups, split = split_groups(rows, x)
        self.assertEqual(len(set(groups[:6])), 1)
        self.assertEqual(set(split), {"train", "validation", "test"})
        for key in set(groups):
            self.assertEqual(len(set(split[groups == key])), 1)
        np.testing.assert_array_equal(split, split_groups(rows, x)[1])
        rows[0]["patient_no"] = ""
        with self.assertRaisesRegex(ValueError, "Missing patient"):
            split_groups(rows, x)

    def test_single_class_is_ineligible(self):
        with self.assertRaisesRegex(ValueError, "both R and S"):
            select([{"drug": "S"}, {"drug": "I"}], np.array(["train"] * 2),
                   "drug", "train")

    def test_load_ordered_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.txt"
            text = "bin_index binned_intensity\n" + "".join(f"{i} 0.1\n" for i in range(6000))
            path.write_text(text, encoding="utf-8")
            self.assertEqual(spectrum(path).shape, (6000,))
            path.write_text(text.replace("5999 ", "5998 "), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bins"):
                spectrum(path)

    def test_species_fallback(self):
        scores = species_scores(["a", "a", "b", ""], np.array([1, 1, 0, 0]),
                                ["a", "b", "new", ""])
        np.testing.assert_allclose(scores, [1, 0, .5, .5])

    def test_validation_does_not_use_test_data(self):
        torch.set_num_threads(2)
        features = np.random.default_rng(42).normal(size=(13, 6000)).astype("float32")
        features[-1] = np.nan
        rows = [{"species": "a", "drug": "RS"[i % 2]} for i in range(12)]
        rows.append({"species": "unknown"})  # No test target available.
        split = np.array(["train"] * 8 + ["validation"] * 4 + ["test"])
        report = compare(rows, features, split, "drug", epochs=1)
        self.assertEqual(len(report["runs"]), 8)
        self.assertEqual(set(report["summary"]), {"species", "logistic", "mlp", "cnn"})
        for run in report["runs"]:
            self.assertTrue(0 <= run["ap"] <= 1)


if __name__ == "__main__":
    unittest.main()
