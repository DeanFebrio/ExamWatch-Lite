"""Run from the project root with: python python/test_preprocessing.py"""

import tempfile
import unittest
from pathlib import Path

from extract_frames import label_at, mmss, output_paths, read_intervals


class PreprocessingTest(unittest.TestCase):
    def test_subject_output_paths(self):
        self.assertEqual(output_paths(Path("data"), "subject1"), (
            Path("data/subject1/frames"),
            Path("data/subject1/manifest.csv"),
            Path("data/subject1/preview.jpg"),
        ))

    def test_mmss_and_interval_boundaries(self):
        self.assertEqual(mmss("0135"), 95)
        self.assertEqual(mmss("1316"), 796)
        for bad in ("0160", "1:35", "abc", "09"):
            with self.assertRaises(ValueError):
                mmss(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gt.txt"
            path.write_text("0135 0204 1\n0200 0205 2\n", encoding="utf-8")
            intervals = read_intervals(path)
            self.assertEqual(label_at(94, intervals), 0)
            self.assertEqual(label_at(95, intervals), 1)
            self.assertEqual(label_at(124, intervals), 1)
            self.assertEqual(label_at(125, intervals), 0)

    def test_empty_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gt.txt"
            path.write_text("", encoding="utf-8")
            self.assertEqual(label_at(100, read_intervals(path)), 0)


if __name__ == "__main__":
    unittest.main()
