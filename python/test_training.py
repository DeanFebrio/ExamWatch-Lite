"""Optional checks for a ready training environment; no training or weight download.

Not run during implementation. Later, from the project root: python python/test_training.py
"""

import tempfile
import unittest
from pathlib import Path

from train import ACTORS, REAL_EXAM, best_threshold, binary_metrics, load_rows, split_subjects


class TrainingTest(unittest.TestCase):
    def test_subjects_never_cross_splits(self):
        subjects = set(ACTORS + REAL_EXAM)
        result = split_subjects(subjects, 42)
        self.assertEqual(result, split_subjects(subjects, 42))
        self.assertEqual([len(result[key]) for key in ("train", "validation", "test")], [14, 4, 6])
        flattened = [subject for group in result.values() for subject in group]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), subjects)
        self.assertEqual([sum(s in ACTORS for s in result[key])
                          for key in ("train", "validation", "test")], [9, 2, 4])
        with self.assertRaises(ValueError):
            split_subjects(subjects - {"subject1"}, 42)

    def test_threshold_includes_equal_scores(self):
        labels, scores = [0, 1, 1, 0], [0.2, 0.7, 0.7, 0.9]
        threshold = best_threshold(labels, scores)
        self.assertEqual(threshold, 0.7)
        result = binary_metrics(labels, scores, threshold)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["f1_positive"], 0.8)

    def test_manifest_rejects_paths_outside_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subject = root / "subject1"
            subject.mkdir()
            (subject / "manifest.csv").write_text(
                "subject_id,video_name,frame_path,timestamp_sec,label\n"
                "subject1,test1.avi,../outside.jpg,0,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_rows(root)


if __name__ == "__main__":
    unittest.main()
