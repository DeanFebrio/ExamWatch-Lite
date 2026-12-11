"""Checks for examwatch_lite.ipynb on CPU with synthetic data: python -m unittest discover -s tests"""

import contextlib
import csv
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT / "examwatch_lite.ipynb"


def code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return [cell for cell in cells if cell["cell_type"] == "code"]


def definition_cells():
    return {cell["id"]: "".join(cell["source"]) for cell in code_cells()
            if "definitions" in cell["metadata"].get("tags", [])}


pipeline = types.ModuleType("examwatch_lite")
for cell_id, cell_source in definition_cells().items():
    exec(compile(cell_source, f"{NOTEBOOK.name}:{cell_id}", "exec"), vars(pipeline))
torch.set_num_threads(1)

SUBJECTS = pipeline.ACTORS + pipeline.REAL_EXAM
# (label, codes) per second; every subject has both classes and three behaviour codes.
PATTERN = ((0, ""), (1, "2"), (1, "1;2"), (0, ""), (1, "3"), (0, ""))
REAL_COMPARISON_BUILDER = pipeline.mobilenet_v3_small_comparison


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()) as output:
        result = function(*args, **kwargs)
    return result, output.getvalue()


def make_frames(root, seed=0):
    rng = np.random.default_rng(seed)
    for subject in SUBJECTS:
        frames = root / subject / "frames"
        frames.mkdir(parents=True)
        lines = [",".join(pipeline.MANIFEST_FIELDS)]
        for second, (label, codes) in enumerate(PATTERN):
            pixels = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(frames / pipeline.frame_name(second))
            lines.append(f"{subject},{subject}1.avi,{subject}/frames/{pipeline.frame_name(second)},"
                         f"{second},{label},{codes}")
        (root / subject / "manifest.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        pipeline.write_json(frames.parent / 'extraction.json', {
            'spec': {'filters': f'fps=1:start_time=0,scale={pipeline.FRAME_WIDTH}:-2'},
            'frames_sha256': pipeline.frames_hash(frames, len(PATTERN)),
        })


def rows_for(subject_labels):
    """rows/labels for metric tests: {'subjectA': [0, 1, ...], ...}."""
    rows, labels = [], []
    for subject, values in subject_labels.items():
        for second, label in enumerate(values):
            rows.append({"subject_id": subject, "timestamp_sec": second, "label": label,
                         "codes": "2" if label else "", "frame_path": ""})
            labels.append(label)
    return rows, labels


def eda_rows():
    """Two subjects with explicit codes: subject1 (actor) has two events and multi-code seconds."""
    codes = {"subject1": ["", "2", "1;2", "", "", "2", "2", "1;2", ""], "subject10": ["3"] * 4}
    rows = [{"subject_id": subject, "frame_path": "", "timestamp_sec": second, "label": int(bool(code)),
             "codes": code} for subject, values in codes.items() for second, code in enumerate(values)]
    return rows, {"train": ["subject1"], "validation": ["subject10"]}


class NotebookTest(unittest.TestCase):
    def test_eda_runs_with_cells_defined_before_it(self):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        ids = [cell["id"] for cell in cells]
        self.assertLess(ids.index("run-data"), ids.index("eda"))
        self.assertLess(ids.index("eda"), ids.index("run-eda"))
        self.assertLess(ids.index("run-eda"), ids.index("model-title"))
        tags = {cell["id"]: cell["metadata"].get("tags", []) for cell in cells}
        self.assertIn("definitions", tags["eda"])
        self.assertNotIn("definitions", tags["run-eda"])
        scope = {}
        for cell in code_cells():
            if cell["id"] == "run-eda":
                break
            if "definitions" in tags[cell["id"]]:
                exec("".join(cell["source"]), scope)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            data = tmp / "data"
            make_frames(data)
            rows, _ = scope["load_rows"](data)
            split = scope["split_subjects"]({row["subject_id"] for row in rows}, 42)
            out = tmp / "eda"
            quiet(scope["run_eda"], rows, split, data, out, pixel_samples=2)
            self.assertEqual({path.name for path in out.iterdir()}, set(scope["EDA_FILES"]))
            self.assertEqual(list(out.rglob("*.jpg")), [])
            with (out / "eda_pixels.csv").open(encoding="utf-8", newline="") as source:
                pixel_subjects = {row["subject_id"] for row in csv.DictReader(source)}
            self.assertTrue(pixel_subjects)
            self.assertFalse(pixel_subjects & set(split["test"]))
            with (out / "eda_subjects.csv").open(encoding="utf-8", newline="") as source:
                self.assertEqual(len(list(csv.DictReader(source))), 24)
            skipped, _ = quiet(scope["run_eda"], rows, split, data, tmp / "eda0", pixel_samples=0)
            self.assertIsNone(skipped["pixels"])
            self.assertEqual(list((tmp / "eda0").glob("eda_pixels.*")), [])

    def test_committed_notebook_has_no_outputs(self):
        for cell in code_cells():
            self.assertEqual(cell["outputs"], [], cell["id"])
            self.assertIsNone(cell["execution_count"], cell["id"])

    def test_postprocessing_available_before_first_training_call(self):
        scope = {}
        for cell in code_cells():
            if cell['id'] == 'run-train-main':
                break
            if 'definitions' in cell['metadata'].get('tags', []):
                exec(''.join(cell['source']), scope)
        else:
            self.fail('Missing training entry point')
        rows, _ = rows_for({'subject1': [0, 1, 0] + [0] * 7})
        choice, _ = scope['choose_postprocessing'](rows, [0.1, 0.9, 0.2] + [0.1] * 7)
        self.assertEqual(choice['recall'], 1.0)

    def test_every_code_cell_compiles(self):
        for cell in code_cells():
            compile("".join(cell["source"]), f"{NOTEBOOK.name}:{cell['id']}", "exec")

    def test_pretrained_weights_only_in_comparison_cell(self):
        patterns = (r"torchvision\.models", r"IMAGENET1K", r"\bweights\s*=", r"load_state_dict_from_url",
                    r"torch\.hub", r"\btimm\b", r"get_state_dict")
        for cell in code_cells():
            if cell["id"] == "comparison-model":
                continue
            text = "".join(cell["source"])
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text), f"{cell['id']}: {pattern}")


class DataTest(unittest.TestCase):
    def test_mmss_codes_and_interval_boundaries(self):
        self.assertEqual(pipeline.mmss("0135"), 95)
        self.assertEqual(pipeline.mmss("1316"), 796)
        self.assertEqual(pipeline.mmss("10001"), 6001)
        for bad in ("0160", "1:35", "abc", "09"):
            with self.assertRaises(ValueError):
                pipeline.mmss(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gt.txt"
            path.write_text("0135 0204 1\n\n0200 0205 2\n", encoding="utf-8")
            annotations = pipeline.read_annotations(path)
            self.assertEqual(annotations, [(95, 124, "1"), (120, 125, "2")])
            self.assertEqual([pipeline.codes_at(s, annotations) for s in (94, 95, 120, 124, 125)],
                             ["", "1", "1;2", "2", ""])
            self.assertEqual([pipeline.label_at(s, annotations) for s in (94, 95, 124, 125)], [0, 1, 1, 0])
            path.write_text("0200 0135 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pipeline.read_annotations(path)
            path.write_text("", encoding="utf-8")
            self.assertEqual(pipeline.read_annotations(path), [])

    def test_find_raw_root(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            self.assertIsNone(pipeline.find_raw_root(base))
            nested = base / "oep-dataset" / "OEP database"
            (nested / "subject1").mkdir(parents=True)
            (nested / "subject1" / "gt.txt").write_text("", encoding="utf-8")
            self.assertEqual(pipeline.find_raw_root(base), nested)

    def test_subject_split_matches_readme_and_is_stratified(self):
        self.assertEqual(len(set(SUBJECTS)), 24)
        split = pipeline.split_subjects(set(SUBJECTS), 42)
        self.assertEqual(split, pipeline.split_subjects(set(SUBJECTS), 42))
        self.assertEqual(split["validation"], ["subject4", "subject5", "subject11", "subject18"])
        self.assertEqual([len(split[k]) for k in ("train", "validation", "test")], [14, 4, 6])
        self.assertEqual([sum(s in pipeline.ACTORS for s in split[k]) for k in ("train", "validation", "test")],
                         [9, 2, 4])
        flat = [s for group in split.values() for s in group]
        self.assertEqual(sorted(flat), sorted(SUBJECTS))
        self.assertNotEqual(split, pipeline.split_subjects(set(SUBJECTS), 1))
        with self.assertRaises(ValueError):
            pipeline.split_subjects(set(SUBJECTS) - {"subject1"}, 42)

    def test_load_rows_rejects_bad_manifests(self):
        header = ",".join(pipeline.MANIFEST_FIELDS)
        cases = {
            "outside root": f"{header}\nsubject1,a1.avi,../outside.jpg,0,1,2\n",
            "old format": "subject_id,video_name,frame_path,timestamp_sec,label\n"
                          "subject1,a1.avi,subject1/frames/frame_000000.jpg,0,1\n",
            "label without code": f"{header}\nsubject1,a1.avi,subject1/frames/frame_000000.jpg,0,1,\n",
            "time gap": f"{header}\nsubject1,a1.avi,subject1/frames/frame_000001.jpg,1,0,\n",
        }
        for name, text in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                subject = Path(directory) / "subject1"
                (subject / "frames").mkdir(parents=True)
                Image.new("RGB", (8, 8)).save(subject / "frames" / "frame_000000.jpg")
                (subject / "manifest.csv").write_text(text, encoding="utf-8")
                pipeline.write_json(subject / 'extraction.json', {
                    'spec': {'filters': f'fps=1:start_time=0,scale={pipeline.FRAME_WIDTH}:-2'},
                    'frames_sha256': pipeline.frames_hash(subject / 'frames', 1),
                })
                with self.assertRaises(ValueError):
                    pipeline.load_rows(directory)

    def test_trivial_baseline(self):
        self.assertAlmostEqual(pipeline.flag_all_f1(0.25), 0.4)
        self.assertAlmostEqual(pipeline.flag_all_f1(1759 / 6345), 0.434, places=3)


class MetricsTest(unittest.TestCase):
    def test_equal_positive_event_mass_and_validation_event_sweep(self):
        rows, labels = rows_for({'subjectA': [0, 1, 1, 1, 0, 1, 0, 0, 1, 1],
                                 'subjectB': [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]})
        weights = pipeline.event_loss_weights(rows)
        np.testing.assert_allclose([weights[1:4].sum(), weights[5], weights[8:10].sum(), weights[10:12].sum()], 2)
        np.testing.assert_array_equal(weights[np.array(labels) == 0], 1)
        scores = np.random.default_rng(42).integers(0, 6, size=len(rows)) / 6
        best, windows = pipeline.choose_postprocessing(rows, scores)
        for rule in windows:
            values = pipeline.smooth_scores(rows, scores, rule['window_sec'])
            candidates = []
            for threshold in [np.nextafter(values.max(), np.inf), *np.unique(values)]:
                flags = values >= threshold
                events = pipeline.event_metrics(rows, labels, flags)
                if flags.mean() > .4 or events['flagged_clips_per_hour'] > 3600 * pipeline.MAX_CLIPS_PER_SECOND: continue
                recalls = [np.mean(flags[idx][np.asarray(labels)[idx] == 1]) for idx in pipeline.subject_indices(rows).values()]
                macro = round(float(np.mean(recalls)), 12)
                recall = int((flags & np.asarray(labels, dtype=bool)).sum()) / sum(labels)
                feasible = (macro >= round(pipeline.MIN_SUBJECT_RECALL, 12) and recall >= .65
                            and events['events_detected'] / events['events'] >= 58 / 83)
                candidates.append((feasible, float(np.mean(flags == labels)), macro,
                                   -round(events['flagged_clips_per_hour'] * len(rows) / 3600), -int(flags.sum()), -rule['window_sec']))
            self.assertEqual(pipeline.accuracy_selection_key(rule), max(candidates))
        self.assertEqual(pipeline.accuracy_selection_key(best), max(map(pipeline.accuracy_selection_key, windows)))

    def test_recall_budget_ties_and_threshold_match_the_flags(self):
        rows, labels = rows_for({'subjectA': [1, 0, 1, 0, 0], 'subjectB': [0, 0, 1, 0, 0]})
        scores = [0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.15, 0.6, 0.05, 0.01]
        _, windows = pipeline.choose_postprocessing(rows, scores)
        raw = windows[0]
        self.assertEqual((raw['flagged_frames'], raw['true_positive_frames']), (3, 2))
        self.assertEqual(raw['recall'], 2 / 3)
        for rule in windows:
            flags = pipeline.smooth_scores(rows, scores, rule['window_sec']) >= rule['threshold']
            self.assertEqual(int(flags.sum()), rule['flagged_frames'])
            self.assertEqual(int((flags & np.asarray(labels, dtype=bool)).sum()), rule['true_positive_frames'])
            self.assertLessEqual(float(flags.mean()), pipeline.MAX_REVIEW_SHARE)

    def test_budget_single_class_subjects_and_csv_precision(self):
        rows, labels = rows_for({'subjectA': [1, 1, 1, 1], 'subjectB': [0, 0, 0, 0]})
        scores = [0.23333331, 0.15, 0.13, 0.11, 0.23333311, 0.11, 0.11, 0.11]
        choice, windows = pipeline.choose_postprocessing(rows, scores)
        self.assertTrue(all(w['flagged_share'] <= pipeline.MAX_REVIEW_SHARE for w in windows))
        report, table = pipeline.split_report(rows, scores, 1, scores[0], True)
        self.assertIsNone(report['baselines']['subject_macro_ap_constant'])
        self.assertEqual(report['baselines']['ap_subjects'], 0)
        json.dumps(report, allow_nan=False)
        self.assertEqual([int(r['score'] >= scores[0]) for r in table], [r['prediction'] for r in table])
        tied, _ = pipeline.choose_postprocessing(rows, [0.5] * len(rows))
        self.assertEqual(tied['flagged_share'], 0)
        self.assertFalse(tied['feasible'])

    def test_threshold_includes_equal_scores(self):
        rows, labels = rows_for({"subjectA": [0, 1, 1, 0]})
        scores = [0.2, 0.7, 0.7, 0.9]
        threshold, subject_f1 = pipeline.best_threshold(rows, labels, scores)
        self.assertEqual(threshold, 0.7)
        self.assertAlmostEqual(subject_f1, 0.8)
        result = pipeline.binary_metrics(labels, scores, threshold)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["f1"], 0.8)
        self.assertAlmostEqual(result["flagged_share"], 0.75)

    def test_threshold_weights_subjects_equally(self):
        # A long subject whose positives score low would pull a pooled F1 threshold down; per-subject F1
        # averages both subjects equally. Subjects without positives are ignored.
        rows, labels = rows_for({"subjectA": [1, 0] * 40, "subjectB": [1, 0, 0, 0], "subjectC": [0, 0]})
        scores = [0.3, 0.2] * 40 + [0.9, 0.5, 0.1, 0.1] + [0.95, 0.95]
        thresholds, curve = pipeline.subject_f1_curve(rows, labels, scores)
        at = dict(zip(thresholds.tolist(), curve.tolist()))
        self.assertAlmostEqual(at[0.3], (1.0 + 2 / 3) / 2)  # A perfect; B flags 0.9 and 0.5
        self.assertAlmostEqual(at[0.9], (0.0 + 1.0) / 2)
        self.assertEqual(pipeline.best_threshold(rows, labels, scores)[0], 0.3)
        tie_rows, tie_labels = rows_for({"subjectA": [1, 0, 0, 1]})  # F1 2/3 at 0.9 and at 0.1
        self.assertEqual(pipeline.best_threshold(tie_rows, tie_labels, [0.9, 0.8, 0.7, 0.1])[0], 0.9)

    def test_smoothing_never_crosses_subjects(self):
        rows, _ = rows_for({"subjectA": [0, 0, 0], "subjectB": [0, 0, 0, 0], "subjectC": [0]})
        scores = [0, 0, 3, 9, 0, 0, 0, 5]
        smoothed = pipeline.smooth_scores(rows, scores, 3)
        np.testing.assert_allclose(smoothed, [0, 0, 1, 9, 4.5, 3, 0, 5])
        np.testing.assert_allclose(pipeline.smooth_scores(rows, scores, 1), scores)
        np.testing.assert_allclose(pipeline.smooth_scores(rows, scores, 15)[:3], [0, 0, 1])
        with self.assertRaises(ValueError):
            pipeline.smooth_scores(rows, scores, 4)
        shuffled = [rows[1], rows[0]] + rows[2:]
        with self.assertRaisesRegex(ValueError, "consecutive seconds"):
            pipeline.smooth_scores(shuffled, scores, 3)

    def test_event_and_code_metrics(self):
        rows, labels = rows_for({"subjectA": [0, 1, 1, 0, 0, 1], "subjectB": [1, 1, 0, 0]})
        predictions = [0, 0, 1, 0, 1, 0] + [0, 0, 1, 1]
        events = pipeline.event_metrics(rows, labels, predictions)
        self.assertEqual((events["events"], events["events_detected"], events["false_positive_seconds"]), (3, 1, 3))
        self.assertAlmostEqual(events["false_positive_minutes_per_hour"], 3 / 60 / (10 / 3600))
        flag_all = pipeline.event_metrics(rows, labels, [1] * 10)
        self.assertEqual((flag_all["events_detected"], flag_all["false_positive_seconds"]), (3, 5))
        baselines = pipeline.subject_baselines(rows)
        self.assertAlmostEqual(baselines["subject_macro_ap_constant"], 0.5)
        self.assertAlmostEqual(baselines["subject_mean_f1_flag_every_frame"], 2 / 3)
        codes = pipeline.code_metrics(rows, predictions)
        self.assertEqual(codes["2"], {"subjects": 2, "overlap_seconds": 0, "frames": 5, "frame_recall": 0.2, "events": 3, "event_recall": 1 / 3})
        self.assertEqual(pipeline.runs_of([1, 1, 0, 1]), [(0, 2), (3, 4)])
        self.assertEqual(pipeline.runs_of([]), [])

    def test_subject_macro_ap_weights_subjects_equally(self):
        rows, labels = rows_for({"subjectA": [0, 1] * 50, "subjectB": [0, 1]})
        scores = [0.1, 0.9] * 50 + [0.9, 0.1]  # perfect on the long subject, wrong on the short one
        self.assertAlmostEqual(pipeline.subject_macro_ap(rows, labels, scores), 0.75)
        self.assertGreater(pipeline.average_precision(labels, scores), 0.95)

    def test_learning_rate_schedule(self):
        lr = [pipeline.learning_rate_at(step, 10, 3, 1.0) for step in range(11)]
        self.assertAlmostEqual(lr[0], 1 / 3)
        self.assertAlmostEqual(lr[2], 1.0)
        self.assertAlmostEqual(lr[3], 1.0)
        self.assertAlmostEqual(lr[9], 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 6 / 7)))
        self.assertAlmostEqual(lr[10], 0.01)
        self.assertTrue(all(a >= b for a, b in zip(lr[3:], lr[4:])))


class ModelTest(unittest.TestCase):
    def test_motion_uses_only_adjacent_frames_with_shared_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dark = Image.new('RGB', (32, 32))
            light = Image.new('RGB', (32, 32), 'white')
            dark.save(root / 'dark.png')
            light.save(root / 'light.png')
            rows = [dict(subject_id=subject, timestamp_sec=second, frame_path=path, label=0)
                    for subject, second, path in (('a', 0, 'dark.png'), ('a', 1, 'light.png'),
                                                  ('a', 3, 'dark.png'), ('b', 0, 'light.png'),
                                                  ('b', 1, 'light.png'))]
            config = {**pipeline.DEFAULT_CONFIG, 'image_width': 32, 'image_height': 32}
            rgb = pipeline.make_loader(root, rows, config).dataset
            motion = pipeline.make_loader(root, rows, {**config, 'motion_input': True}).dataset
            expected = torch.tensor([0., 1., 0., 0., 0.]).view(-1, 1, 1).expand(-1, 32, 32)
            images = torch.stack([motion[i][0] for i in range(len(rows))])
            torch.testing.assert_close(images[:, 3], expected, atol=0.0002, rtol=0)
            for index in range(len(rows)):
                torch.testing.assert_close(images[index, :3], rgb[index][0])
            augmented = pipeline.make_loader(root, rows, {**config, 'motion_input': True}, training=True).dataset
            rgb_augmented = pipeline.make_loader(root, rows, config, training=True).dataset
            with torch.random.fork_rng(devices=[]):
                rng = torch.get_rng_state()
                frame = augmented[4][0]
                after = torch.get_rng_state()
                torch.set_rng_state(rng)
                torch.testing.assert_close(frame[:3], rgb_augmented[4][0])
                self.assertTrue(torch.equal(after, torch.get_rng_state()))
                self.assertEqual(torch.count_nonzero(frame[3]).item(), 0)

    def test_transforms_keep_the_whole_frame(self):
        image = Image.new("RGB", (40, 30), (128, 128, 128))
        main, comparison = pipeline.MAIN_ARCHITECTURE, pipeline.COMPARISON_ARCHITECTURE
        train = pipeline.image_transform(48, 64, main, training=True)
        self.assertEqual(tuple(train(image).shape), (3, 48, 64))
        evaluate = pipeline.image_transform(48, 64, main)
        self.assertEqual(tuple(evaluate(image).shape), (3, 48, 64))
        self.assertTrue(torch.equal(evaluate(image), evaluate(image)))
        self.assertLess(evaluate(image).abs().max().item(), 0.01)  # mid-grey -> 0 with [-1, 1] scaling
        self.assertEqual(pipeline.INPUT_NORMALIZATION[main], ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        self.assertNotEqual(pipeline.INPUT_NORMALIZATION[comparison], pipeline.INPUT_NORMALIZATION[main])
        self.assertGreater(pipeline.image_transform(48, 64, comparison)(image).abs().max().item(), 0.05)

    def test_main_model_is_small_and_randomly_initialized(self):
        model = pipeline.build_model(pipeline.MAIN_ARCHITECTURE).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 3, 144, 192)).shape), (2, 1))
            self.assertEqual(tuple(model(torch.randn(2, 3, 48, 64)).shape), (2, 1))
        self.assertEqual(pipeline.count_parameters(model), 545_405)
        self.assertEqual(pipeline.count_macs(model, 144, 192), 32_974_080)
        with torch.random.fork_rng(devices=[]):
            rng = torch.get_rng_state()
            rgb = pipeline.build_model(pipeline.MAIN_ARCHITECTURE).eval()
            after = torch.get_rng_state()
            torch.set_rng_state(rng)
            motion = pipeline.build_model(pipeline.MAIN_ARCHITECTURE, motion_input=True).eval()
            self.assertTrue(torch.equal(after, torch.get_rng_state()))
        frame = torch.randn(2, 4, 48, 64)
        with torch.no_grad():
            torch.testing.assert_close(motion(frame), rgb(frame[:, :3]))
        self.assertEqual(pipeline.count_parameters(motion), 545_549)
        self.assertEqual(pipeline.count_macs(motion, 144, 192), 33_969_408)
        self.assertEqual(pipeline.DEFAULT_CONFIG["image_height"], 144)
        self.assertEqual(pipeline.DEFAULT_CONFIG["image_width"], 192)
        residual = [m for m in model.modules() if isinstance(m, pipeline.InvertedResidual) and m.use_residual]
        self.assertEqual(len(residual), 5)
        self.assertTrue(all(torch.all(block.project_bn.weight == 0) for block in residual))
        self.assertTrue(torch.all(model.classifier[-1].bias == 0))
        for module in model.modules():
            self.assertFalse(type(module).__module__.startswith("torchvision"))

    def test_main_model_never_builds_the_comparison(self):
        with mock.patch.object(pipeline, "mobilenet_v3_small_comparison", side_effect=AssertionError):
            self.assertIsInstance(pipeline.build_model(pipeline.MAIN_ARCHITECTURE), pipeline.ExamWatchNet)
        with self.assertRaises(ValueError):
            pipeline.build_model("resnet50")

    def test_comparison_model_builds_offline(self):
        model = pipeline.build_model(pipeline.COMPARISON_ARCHITECTURE).eval()  # no download
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 3, 48, 64)).shape), (2, 1))
        self.assertGreater(pipeline.count_parameters(model), pipeline.count_parameters(pipeline.ExamWatchNet()))


class GuardTest(unittest.TestCase):
    def test_scaler_rejected_updates_restore_batchnorm(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1))
        batch = [(torch.randn(2, 4), torch.ones(2))]
        before = {name: value.clone() for name, value in model.state_dict().items()}
        model[1].weight.register_hook(lambda g: torch.full_like(g, float('inf')))
        with self.assertRaisesRegex(RuntimeError, 'No valid optimizer update'):
            pipeline.one_epoch(model, batch, torch.nn.BCEWithLogitsLoss(), torch.device('cpu'),
                               torch.optim.SGD(model.parameters(), lr=0.1), torch.amp.GradScaler('cpu'),
                               lr_at=lambda step: 0.1)
        self.assertTrue(all(torch.equal(before[name], value) for name, value in model.state_dict().items()))

    def test_non_finite_steps_are_skipped_not_applied(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 1))
        loader = [(torch.randn(2, 4), torch.ones(2)) for _ in range(8)]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        bce = torch.nn.BCEWithLogitsLoss()
        calls = []

        def criterion(logits, targets):
            calls.append(1)
            loss = bce(logits, targets)
            return loss * math.inf if len(calls) == 1 else loss

        loss, _ = pipeline.one_epoch(model, loader, criterion, torch.device("cpu"), optimizer, scaler,
                                     lr_at=lambda step: 0.1)
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            pipeline.one_epoch(model, loader, lambda logits, targets: bce(logits, targets) * math.inf,
                               torch.device("cpu"), optimizer, scaler, lr_at=lambda step: 0.1)

    def test_checkpoint_with_nan_weights_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                pipeline.save_checkpoint(path, {"model": {"w": torch.tensor([1.0, math.nan])}, "best_model": None})
            self.assertFalse(path.exists())
            pipeline.save_checkpoint(path, {"model": {"w": torch.tensor([1.0])}, "best_model": None})
            self.assertTrue(path.exists())

    def test_preview_of_unknown_subject_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "No frames"):
            pipeline.preview_sheet([], ".", "subjekt1")


class EdaTest(unittest.TestCase):
    def test_label_runs_and_subject_table(self):
        rows, split = eda_rows()
        table = {row["subject_id"]: row for row in pipeline.eda_subject_table(rows, split)}
        self.assertEqual(list(table), ["subject1", "subject10"])
        first = table["subject1"]
        self.assertEqual((first["split"], first["group"], first["frames"], first["positives"]), ("train", "actor", 9, 5))
        self.assertEqual((first["events"], first["median_event_sec"], first["max_event_sec"]), (2, 2.5, 3))
        self.assertEqual(first["median_gap_sec"], 2.0)  # gaps before the first and after the last event excluded
        self.assertEqual(first["multi_code_seconds"], 2)
        self.assertAlmostEqual(first["positive_share"], round(5 / 9, 4))
        last = table["subject10"]
        self.assertEqual((last["split"], last["group"], last["events"], last["max_event_sec"]),
                         ("validation", "real_exam", 1, 4))
        self.assertIsNone(last["median_gap_sec"])
        labels = [row["label"] for row in rows]
        self.assertEqual(sum(row["events"] for row in table.values()),
                         pipeline.event_metrics(rows, labels, [0] * len(rows))["events"])
        runs = pipeline.eda_label_runs(rows)
        self.assertEqual([(r["label"], r["start_sec"], r["length_sec"]) for r in runs if r["subject_id"] == "subject1"],
                         [(0, 0, 1), (1, 1, 2), (0, 3, 2), (1, 5, 3), (0, 8, 1)])
        self.assertEqual([r["codes"] for r in runs if r["subject_id"] == "subject1" and r["label"]], ["1;2", "1;2"])

    def test_event_windows_and_code_table(self):
        rows, split = eda_rows()
        windows = {(row["split"], row["window_sec"]): row for row in pipeline.eda_event_windows(rows, split)}
        self.assertEqual({w: windows["train", w]["events_at_least_window"] for w in (1, 3, 5)}, {1: 2, 3: 1, 5: 0})
        self.assertAlmostEqual(windows["train", 3]["positive_share_in_such_events"], 0.6)
        self.assertAlmostEqual(windows["train", 3]["event_share_at_least_window"], 0.5)
        self.assertEqual({w: windows["validation", w]["events_at_least_window"] for w in (1, 3, 5)}, {1: 1, 3: 1, 5: 0})
        codes = {(row["split"], row["code"]): row for row in pipeline.eda_code_table(rows, split)}
        self.assertEqual(list(codes), [("train", "1"), ("train", "2"), ("train", "multi"),
                                       ("validation", "3"), ("validation", "multi")])
        self.assertEqual((codes["train", "1"]["seconds"], codes["train", "1"]["events"]), (2, 2))
        self.assertEqual((codes["train", "2"]["seconds"], codes["train", "2"]["events"]), (5, 2))
        self.assertAlmostEqual(codes["train", "1"]["share_of_positive_seconds"], 0.4)
        self.assertEqual(codes["train", "multi"]["seconds"], 2)
        self.assertEqual(codes["validation", "multi"]["seconds"], 0)
        self.assertEqual((codes["validation", "3"]["seconds"], codes["validation", "3"]["subjects"]), (4, 1))

    def test_pixel_samples_read_only_requested_subjects(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            make_frames(data)
            rows, _ = pipeline.load_rows(data)
            original = pipeline.Image.open
            opened = []

            def spy(path, *args, **kwargs):
                opened.append(Path(path))
                return original(path, *args, **kwargs)

            with mock.patch.object(pipeline.Image, "open", side_effect=spy):
                samples = pipeline.eda_pixel_samples(rows, data, ["subject1"], per_subject=2)
            self.assertTrue(opened)
            self.assertTrue(all(path.parent.parent.name == "subject1" for path in opened))
            self.assertTrue(all(sample["subject_id"] == "subject1" for sample in samples))
            self.assertEqual(sorted(sample["label"] for sample in samples), [0, 0, 1, 1])
            self.assertEqual([s["timestamp_sec"] for s in samples if s["motion"] is None], [0])
            for sample in samples:
                self.assertTrue(0 <= sample["brightness"] <= 1)
                self.assertTrue(sample["motion"] is None or 0 <= sample["motion"] <= 1)

            def gray(second):
                with original(data / "subject1" / "frames" / pipeline.frame_name(second)) as image:
                    return np.asarray(image.convert("L"), dtype=np.float32) / 255

            sample = next(s for s in samples if s["timestamp_sec"] == 4)
            self.assertAlmostEqual(sample["motion"], float(np.abs(gray(4) - gray(3)).mean()), places=6)
            summary = pipeline.eda_pixel_summary(samples, {"train": ["subject1"]})
            self.assertEqual([row["subject_id"] for row in summary], ["subject1", "gabungan"])
            scored = [s["label"] for s in samples if s["motion"] is not None]
            for row in summary:
                self.assertAlmostEqual(row["constant_ap"], np.mean(scored))
                self.assertIsNotNone(row["motion_ap"])
            self.assertEqual(pipeline.eda_pixel_samples(rows, data, ["subject1"], per_subject=0), [])


class TrainingTest(unittest.TestCase):
    def test_train_evaluate_resume_and_compare(self):
        # Random synthetic images exercise I/O and resume; OEP detection floors are tested in MetricsTest.
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(pipeline, 'MIN_FRAME_RECALL', 0), \
                mock.patch.object(pipeline, 'MIN_EVENT_FRACTION', 0), mock.patch.object(pipeline, 'MIN_SUBJECT_RECALL', 0), \
                mock.patch("torch.cuda.is_available", return_value=False):
            tmp = Path(directory)
            data = tmp / "data"
            make_frames(data)
            config = {"data_dir": str(data), "output_dir": str(tmp / "runs" / "main"), "image_height": 48,
                      "image_width": 64, "batch_size": 8, "epochs": 2, "warmup_epochs": 1, "patience": 5,
                      "workers": 0, "motion_input": True}
            original_save = pipeline.save_checkpoint

            def keep_first_epoch(path, value):
                original_save(path, value)
                if path.name == "last.pt" and value["epoch"] == 0:
                    shutil.copy(path, tmp / "epoch1.pt")

            # Main model: trained without ever constructing the pretrained comparison.
            with mock.patch.object(pipeline, "save_checkpoint", side_effect=keep_first_epoch), \
                    mock.patch.object(pipeline, "mobilenet_v3_small_comparison", side_effect=AssertionError):
                main, _ = quiet(pipeline.train, config)
                self.assertFalse((main / "test_metrics.json").exists())
                validation_only, _ = quiet(pipeline.evaluate, main, latency_runs=2)
                self.assertEqual(validation_only['stage'], 'validation')
                self.assertFalse((main / 'test_predictions.csv').exists())
                with mock.patch.object(pipeline, 'MIN_FRAME_RECALL', 1.0), self.assertRaisesRegex(ValueError, 'No feasible'):
                    quiet(pipeline.evaluate, main, latency_runs=2, final_test=True)
                self.assertFalse((main / 'final_protocol.json').exists())
                summary, _ = quiet(pipeline.evaluate, main, latency_runs=2, final_test=True)
                compression = json.loads((main / 'compression.json').read_text())['variants']
                self.assertLess(compression['fp16']['artifact_bytes'], compression['fp32']['artifact_bytes'])
                # Exports are checked on a small validation sample only, never on test (CPU fp16 is very slow).
                self.assertEqual(compression['fp16']['sample_frames'], 24)
                self.assertNotIn('test', compression['fp16'])
                self.assertLess(compression['fp32']['max_abs_score_diff'], 1e-4)
                fp32 = compression['fp32']
                mismatches = round((1 - fp32['flag_agreement']) * fp32['sample_frames'])
                self.assertLessEqual(mismatches, fp32['boundary_frames'])
                exported = json.loads((main / 'examwatch_fp16.json').read_text())
                self.assertEqual(exported['threshold'], json.loads((main / 'summary.json').read_text())['threshold'])
                self.assertTrue(exported['motion_input'])

            for name in pipeline.SHARE_FILES + ("last.pt",):
                self.assertTrue((main / name).is_file(), name)
            self.assertEqual(summary["architecture"], "examwatch_cnn")
            self.assertIsNone(summary["pretrained_weights"])
            self.assertEqual(summary["parameters"], 545_549)
            self.assertIn(summary["smoothing_window_sec"], pipeline.SMOOTHING_WINDOWS)
            test = json.loads((main / "test_metrics.json").read_text(encoding="utf-8"))
            validation = json.loads((main / "validation_metrics.json").read_text(encoding="utf-8"))
            self.assertFalse(test["threshold_tuned_on_this_split"])
            self.assertTrue(validation["threshold_tuned_on_this_split"])
            self.assertTrue(validation['motion_input'])
            self.assertIsNone(validation['v6_accuracy_target']['stretch_passed'])
            self.assertEqual(len(test["per_subject"]), 6)
            self.assertEqual(sorted(test["per_code"]), ["1", "2", "3"])
            self.assertAlmostEqual(test["baselines"]["flag_every_frame_f1"], pipeline.flag_all_f1(0.5))
            self.assertAlmostEqual(test["baselines"]["subject_macro_ap_constant"], 0.5)
            for key in ("raw_average_precision", "raw_subject_macro_ap", "smoothed_average_precision",
                        "subject_mean_f1"):
                self.assertIsNotNone(test[key], key)
            self.assertEqual(summary["test_raw_ap"], test["raw_average_precision"])
            self.assertGreater(summary["jpeg_to_logit_ms"], 0)
            report = (main / "HASIL.md").read_text(encoding="utf-8")
            self.assertIn("Model **utama**", report)
            self.assertIn("torch.sigmoid", report)
            config_json = json.loads((main / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config_json["preprocessing"]["mean"], [0.5, 0.5, 0.5])
            best = torch.load(main / "best.pt", weights_only=True)
            self.assertEqual((best["architecture"], best["pretrained_weights"]), ("examwatch_cnn", None))
            last = torch.load(main / "last.pt", weights_only=True)
            self.assertEqual((last["epoch"], last["finished"], len(last["history"])), (1, True, 2))
            self.assertGreater(torch.count_nonzero(last['model']['features.0.0.weight'][:, 3]).item(), 0)

            # Evaluation refuses changed manifests.
            manifest = data / "subject1" / "manifest.csv"
            original_manifest = manifest.read_text(encoding="utf-8")
            manifest.write_text(original_manifest.replace("subject11.avi", "changed1.avi"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same manifests"):
                quiet(pipeline.evaluate, main, latency_runs=2)
            manifest.write_text(original_manifest, encoding="utf-8")

            # Resuming from epoch 1 reproduces epoch 2 exactly.
            resumed, _ = quiet(pipeline.train, {**config, "output_dir": str(tmp / "runs" / "resumed"),
                                                "resume_from": str(tmp / "epoch1.pt")})
            history = torch.load(resumed / "last.pt", weights_only=True)["history"]
            for key in ("train_loss", "validation_loss", "validation_subject_ap", "learning_rate"):
                self.assertAlmostEqual(history[1][key], last["history"][1][key], places=5)

            # Re-running a finished run is a no-op; runtime settings may change, training settings may not.
            _, output = quiet(pipeline.train, {**config, "workers": 1})
            self.assertIn("already finished", output)
            self.assertEqual(len(torch.load(main / "last.pt", weights_only=True)["history"]), 2)
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                quiet(pipeline.train, {**config, "learning_rate": 0.01})
            with self.assertRaisesRegex(ValueError, "motion_input"):
                quiet(pipeline.train, {**config, "motion_input": False})
            with self.assertRaises(ValueError):
                pipeline.train({**config, "weights_path": "x"})
            with self.assertRaisesRegex(ValueError, "not a last.pt"):
                quiet(pipeline.train, {**config, "output_dir": str(tmp / "runs" / "from_best"),
                                       "resume_from": str(main / "best.pt")})

            # A finished last.pt resumed into a new folder still yields a complete, shareable result.
            moved, _ = quiet(pipeline.train, {**config, "output_dir": str(tmp / "moved" / "examwatch_cnn"),
                                              "resume_from": str(main / "last.pt")})
            moved_summary, _ = quiet(pipeline.evaluate, moved, latency_runs=2, final_test=True)
            self.assertTrue((moved / 'last.pt').is_file())
            self.assertTrue(pipeline.write_comparison([moved_summary], moved.parent).is_file())
            self.assertEqual((moved / "history.csv").read_text(), (main / "history.csv").read_text())

            # No work is started with an exhausted budget. A paused checkpoint cannot open test.
            _, output = quiet(pipeline.train, {**config, "output_dir": str(tmp / "runs" / "budget"),
                                               "epochs": 3, "time_limit_minutes": 0})
            self.assertIn("Time budget", output)
            self.assertFalse((tmp / 'runs' / 'budget' / 'best.pt').exists())
            paused, _ = quiet(pipeline.train, {**config, 'output_dir': str(tmp / 'paused'),
                                                'resume_from': str(tmp / 'epoch1.pt'), 'time_limit_minutes': 0})
            with self.assertRaisesRegex(ValueError, 'unfinished'):
                pipeline.evaluate(paused, final_test=True)

            # Another training seed keeps the same subjects in every split.
            other, _ = quiet(pipeline.train, {**config, "output_dir": str(tmp / "runs" / "seed7"), "seed": 7,
                                              "epochs": 1, "warmup_epochs": 0})
            self.assertEqual((other / "splits.json").read_text(), (main / "splits.json").read_text())

            # Pretrained comparison: same pipeline; ImageNet weights requested on a fresh run only.
            calls = []

            def offline_builder(pretrained):
                calls.append(pretrained)
                return REAL_COMPARISON_BUILDER(False)

            with mock.patch.object(pipeline, "mobilenet_v3_small_comparison", side_effect=offline_builder):
                comparison, _ = quiet(pipeline.train, {**config, "motion_input": False,
                                                        "architecture": pipeline.COMPARISON_ARCHITECTURE,
                                                       "output_dir": str(tmp / "runs" / "comparison")})
                comparison_summary, _ = quiet(pipeline.evaluate, comparison, latency_runs=2, final_test=True)
            self.assertEqual(calls, [True, False])  # train (fresh) -> pretrained, evaluate -> from best.pt
            self.assertEqual(comparison_summary["pretrained_weights"], "ImageNet")
            self.assertIn("pembanding", (comparison / "HASIL.md").read_text(encoding="utf-8"))

            bundle = pipeline.write_comparison([summary, comparison_summary], tmp / "runs")
            table = (tmp / "runs" / "PERBANDINGAN.md").read_text(encoding="utf-8")
            self.assertIn("acak (model utama)", table)
            self.assertIn("ImageNet (pembanding)", table)
            self.assertIn("Tandai semua frame", table)
            with ZipFile(bundle) as archive:
                names = archive.namelist()
            self.assertFalse(any(n.endswith(('.pt', '.ts', '_predictions.csv', '_errors.csv')) for n in names))
            self.assertIn("comparison/HASIL.md", names)
            self.assertFalse(any(name.endswith("last.pt") or name.endswith(".jpg") for name in names))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and FFprobe are not installed")
class PreprocessingTest(unittest.TestCase):
    def test_extract_reuse_repair_and_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            subject = tmp / "raw" / "OEP database" / "subject1"
            subject.mkdir(parents=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc=duration=6:size=640x480:rate=10", "-c:v", "mjpeg", str(subject / "alice1.avi")],
                           check=True)
            (subject / "alice2.avi").write_bytes(b"wearcam is ignored")
            (subject / "gt.txt").write_text("0001 0003 2\n0002 0004 1\n", encoding="utf-8")
            raw = pipeline.find_raw_root(tmp / "raw")
            data = tmp / "data"
            frames = data / "subject1" / "frames"

            _, output = quiet(pipeline.prepare_dataset, raw, data, parallel=1)
            self.assertIn("(extracted)", output)
            rows, _ = pipeline.load_rows(data)
            self.assertIn(len(rows), (6, 7))
            self.assertEqual([row["codes"] for row in rows[:5]], ["", "2", "1;2", "1", ""])
            self.assertEqual([row["label"] for row in rows[:5]], [0, 1, 1, 1, 0])
            with Image.open(data / rows[0]["frame_path"]) as image:
                self.assertEqual(image.width, pipeline.FRAME_WIDTH)

            _, output = quiet(pipeline.prepare_dataset, raw, data, parallel=1)
            self.assertIn("existing frames reused", output)

            old_digest = pipeline.load_rows(data)[1]
            Image.new('RGB', (640, 480)).save(frames / pipeline.frame_name(0))
            with self.assertRaisesRegex(ValueError, 'images changed'):
                pipeline.load_rows(data)
            _, output = quiet(pipeline.prepare_dataset, raw, data, parallel=1)
            self.assertIn('(extracted)', output)
            self.assertEqual(old_digest, pipeline.load_rows(data)[1])

            (frames / pipeline.frame_name(2)).unlink()  # damaged output and a leftover partial folder
            (frames.with_name("frames.partial")).mkdir()
            (frames.with_name("frames.partial") / "frame_000000.jpg").write_bytes(b"x")
            _, output = quiet(pipeline.prepare_dataset, raw, data, parallel=1)
            self.assertIn("(extracted)", output)
            self.assertFalse(frames.with_name("frames.partial").exists())
            self.assertEqual(len(pipeline.load_rows(data)[0]), len(rows))

            (frames / "notes.txt").write_text("not a frame", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                quiet(pipeline.prepare_dataset, raw, data, parallel=1)
            self.assertTrue((frames / "notes.txt").is_file())
            (frames / "notes.txt").unlink()

            (subject / "gt.txt").write_text("0001 0010 2\n", encoding="utf-8")  # ends after the 6 s video
            with self.assertRaises(RuntimeError):
                quiet(pipeline.prepare_dataset, raw, data, parallel=1)
            with self.assertRaises(ValueError):
                pipeline.prepare_dataset(raw, raw / "frames")


if __name__ == "__main__":
    unittest.main()
