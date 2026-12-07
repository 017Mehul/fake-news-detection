import unittest
import pandas as pd
from benchmark_holdout import strict_holdout, evaluate


class HoldoutTests(unittest.TestCase):
    def sample(self):
        rows = [
            ("official audit verified source alpha", "A", "2025-01-01", 0),
            ("official audit verified source bravo", "B", "2025-01-04", 0),
            ("official audit verified source charlie", "C", "2025-01-05", 0),
            ("false miracle viral hoax alpha", "A", "2025-01-01", 1),
            ("false miracle viral hoax bravo", "B", "2025-01-04", 1),
            ("false miracle viral hoax charlie", "C", "2025-01-05", 1),
            ("official audit delta", "Held", "2026-01-01", 0),
            ("verified source echo", "Held", "2026-02-01", 0),
            ("false miracle delta", "Held", "2026-03-01", 1),
            ("viral hoax echo", "Held", "2026-04-01", 1),
            (" OFFICIAL AUDIT VERIFIED SOURCE  ALPHA ", "Held", "2026-01-02", 0),
            ("old held article", "Held", "2025-01-01", 0),
            ("later known article", "A", "2026-01-01", 1),
            ("conflict", "A", "2025-05-01", 1),
            ("conflict", "Held", "2026-02-07", 0),
        ]
        return pd.DataFrame(rows, columns=["text", "publisher", "date", "label"])

    def test_blocks_publisher_and_time_leakage_and_removes_copies(self):
        train, test, removed, excluded = strict_holdout(self.sample(), "2026-01-01", ["held"])
        self.assertFalse(set(train.publisher) & set(test.publisher))
        self.assertLess(train.date.max(), test.date.min())
        self.assertFalse(set(train.text_key) & set(test.text_key))
        self.assertEqual((len(train), len(test), removed, excluded), (6, 4, 3, 2))

    def test_models_run_and_report_two_by_two_matrix(self):
        result = evaluate(self.sample(), "2026-01-01", ["HELD"])
        self.assertEqual(result["test"]["articles"], 4)
        for item in result["models"].values():
            self.assertEqual(sum(map(sum, item["confusion_matrix"])), 4)

    def test_bad_date_or_unknown_publisher_rejected(self):
        frame = self.sample()
        with self.assertRaises(ValueError):
            strict_holdout(frame, "2026-01-01", ["missing"])
        frame.loc[0, "date"] = "1/2/2025"
        with self.assertRaises(ValueError):
            strict_holdout(frame, "2026-01-01", ["held"])

    def test_scores_exact_browser_export_without_exposing_article_text(self):
        import shutil
        import tempfile
        from pathlib import Path
        from benchmark_browser_export import score_holdout

        if not shutil.which("node"):
            self.skipTest("Node is needed for exact browser model evaluation.")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "fixture.csv"
            self.sample().to_csv(source, index=False)
            report = score_holdout(source, "2026-01-01", ["HELD"])
        self.assertEqual(report["test_rows"], 4)
        self.assertEqual(sum(map(lambda values: sum(values.values()), report["counts_by_dataset_label"].values())), 4)
        self.assertRegex(report["browser_model_sha256"], r"^[0-9a-f]{64}$")
        self.assertNotIn("official audit delta", repr(report))
