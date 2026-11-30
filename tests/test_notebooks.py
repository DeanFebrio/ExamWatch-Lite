"""CPU checks with synthetic images: python -m unittest discover -s tests."""

import json
import math
import re
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
KAGGLE = PROJECT / "kaggle" / "examwath_lite_1.ipynb"
TRAINING = PROJECT / "03_training.ipynb"


def cells(path):
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def definitions(path):
    return {
        cell["id"]: "".join(cell["source"])
        for cell in cells(path)
        if cell["cell_type"] == "code" and "definitions" in cell["metadata"].get("tags", [])
    }


def load_notebook(path, namespace):
    for key, source in definitions(path).items():
        exec(compile(source, f"{path.name}:{key}", "exec"), vars(namespace))


pipeline = types.ModuleType("notebook_pipeline")
load_notebook(KAGGLE, pipeline)
torch.set_num_threads(1)

CHECKPOINT_KEYS = {
    "epoch", "finished", "model", "optimizer", "scaler", "history", "bad_epochs", "config",
    "manifest_sha256", "splits", "best_f1", "best_loss", "best_epoch", "threshold", "best_model",
    "torch_rng", "loader_rng", "cuda_rng",
}


def count_macs(model, size):
    """Multiply-accumulates of conv and linear layers for one size x size RGB image."""
    total = [0]

    def conv_hook(module, inputs, output):
        total[0] += (output.numel() // output.shape[0] * module.in_channels // module.groups
                     * module.kernel_size[0] * module.kernel_size[1])

    def linear_hook(module, inputs, output):
        total[0] += module.in_features * module.out_features

    hooks = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(linear_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, size, size))
    for hook in hooks:
        hook.remove()
    return total[0]


class TrainingTest(unittest.TestCase):
    def test_subjects_never_cross_splits(self):
        subjects = set(pipeline.ACTORS + pipeline.REAL_EXAM)
        result = pipeline.split_subjects(subjects, 42)
        self.assertEqual(result, pipeline.split_subjects(subjects, 42))
        self.assertEqual([len(result[key]) for key in ("train", "validation", "test")], [14, 4, 6])
        flattened = [subject for group in result.values() for subject in group]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), subjects)
        self.assertEqual([sum(s in pipeline.ACTORS for s in result[key])
                          for key in ("train", "validation", "test")], [9, 2, 4])
        with self.assertRaises(ValueError):
            pipeline.split_subjects(subjects - {"subject1"}, 42)

    def test_threshold_includes_equal_scores(self):
        labels, scores = [0, 1, 1, 0], [0.2, 0.7, 0.7, 0.9]
        threshold = pipeline.best_threshold(labels, scores)
        self.assertEqual(threshold, 0.7)
        result = pipeline.binary_metrics(labels, scores, threshold)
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
                pipeline.load_rows(root)

    def test_model_output_shape(self):
        model = pipeline.make_model().eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 3, 192, 192)).shape), (2, 1))
            self.assertEqual(tuple(model(torch.randn(2, 3, 64, 64)).shape), (2, 1))
        model.train()
        self.assertEqual(tuple(model(torch.randn(1, 3, 192, 192)).shape), (1, 1))

    def test_parameter_and_compute_budget(self):
        model = pipeline.make_model()
        params = sum(p.numel() for p in model.parameters())
        macs = count_macs(model, 192)
        print(f"\n{pipeline.ARCHITECTURE}: {params:,} parameters, {macs:,} MACs at 192x192")
        self.assertGreaterEqual(params, 300_000)
        self.assertLessEqual(params, 1_000_000)
        self.assertLess(macs, 60_000_000)
        self.assertEqual(pipeline.DEFAULT_CONFIG["image_size"], 192)
        self.assertEqual(pipeline.ARCHITECTURE, "examwatch_cnn")

    def test_initialization(self):
        model = pipeline.make_model()
        blocks = [m for m in model.modules() if isinstance(m, pipeline.InvertedResidual)]
        residual = [block for block in blocks if block.use_residual]
        self.assertEqual(len(residual), 5)
        for block in residual:
            self.assertTrue(torch.all(block.project_bn.weight == 0))
        self.assertTrue(torch.all(blocks[-1].project_bn.weight == 1))  # S6-1 has no residual.
        self.assertTrue(torch.all(model.classifier[-1].bias == 0))
        for module in model.modules():
            self.assertFalse(type(module).__module__.startswith("torchvision"))

    def test_no_pretrained_references(self):
        for path in (TRAINING, KAGGLE):
            text = "\n".join(definitions(path).values())
            for pattern in (r"torchvision\.models", r"from torchvision import[^\n]*\bmodels\b", r"mobilenet",
                            r"pretrain", r"weights_path", r"\btimm\b", r"torch\.hub",
                            r"load_state_dict_from_url", r"(?-i:_Weights\b)", r"features\.eval\(\)",
                            r"requires_grad_\("):
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), f"{path.name}: {pattern}")
        self.assertNotIn("weights_path", pipeline.DEFAULT_CONFIG)
        self.assertNotIn("finetune_epochs", pipeline.DEFAULT_CONFIG)

    def test_learning_rate_schedule(self):
        lr = [pipeline.learning_rate_at(step, 10, 3, 1.0) for step in range(11)]
        self.assertAlmostEqual(lr[0], 1 / 3)
        self.assertAlmostEqual(lr[2], 1.0)
        self.assertAlmostEqual(lr[3], 1.0)
        self.assertAlmostEqual(lr[9], 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 6 / 7)))
        self.assertAlmostEqual(lr[10], 0.01)
        self.assertTrue(all(a >= b for a, b in zip(lr[3:], lr[4:])))
        self.assertAlmostEqual(pipeline.learning_rate_at(0, 10, 0, 1.0), 1.0)

    def test_transforms(self):
        image = Image.new("RGB", (40, 30), (200, 30, 90))
        self.assertEqual(tuple(pipeline.image_transform(64, training=True)(image).shape), (3, 64, 64))
        evaluate = pipeline.image_transform(64)
        self.assertEqual(tuple(evaluate(image).shape), (3, 64, 64))
        self.assertTrue(torch.equal(evaluate(image), evaluate(image)))

    def test_shared_cells_match_kaggle(self):
        kaggle = definitions(KAGGLE)
        for path in sorted(PROJECT.glob("0*.ipynb")):
            for key, source in definitions(path).items():
                if key in kaggle:
                    self.assertEqual(source, kaggle[key], f"{path.name}:{key}")
        for path in (KAGGLE, *sorted(PROJECT.glob("0*.ipynb"))):
            for cell in cells(path):
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"{path.name}:{cell['id']}", "exec")

    def test_train_smoke_and_resume(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            data = tmp / "data"
            for subject in pipeline.ACTORS + pipeline.REAL_EXAM:
                frames = data / subject / "frames"
                frames.mkdir(parents=True)
                lines = ["subject_id,video_name,frame_path,timestamp_sec,label"]
                for second, label in enumerate((0, 1, 0, 1)):
                    pixels = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
                    Image.fromarray(pixels).save(frames / f"frame_{second:06d}.jpg")
                    lines.append(f"{subject},webcam1.avi,{subject}/frames/frame_{second:06d}.jpg,{second},{label}")
                (data / subject / "manifest.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            config = {"data_dir": str(data), "output_dir": str(tmp / "run"), "image_size": 64,
                      "batch_size": 8, "epochs": 2, "warmup_epochs": 1, "patience": 5, "workers": 0}
            original = pipeline.save_checkpoint

            def keep_first_epoch(path, value):
                original(path, value)
                if path.name == "last.pt" and value["epoch"] == 0:
                    shutil.copy(path, tmp / "epoch1.pt")

            with mock.patch("torch.cuda.is_available", return_value=False), \
                    mock.patch.object(pipeline, "save_checkpoint", side_effect=keep_first_epoch):
                pipeline.train(config)
            run = tmp / "run"
            self.assertFalse((run / "test_metrics.json").exists())
            pipeline.evaluate(run)
            self.assertEqual(pipeline.evaluate(run, data), run / "examwatch_results.zip")
            manifest = data / "subject1" / "manifest.csv"
            original_manifest = manifest.read_text(encoding="utf-8")
            manifest.write_text(original_manifest.replace("webcam1.avi", "changed1.avi"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same manifests"):
                pipeline.evaluate(run, data)
            manifest.write_text(original_manifest, encoding="utf-8")
            for name in ("best.pt", "last.pt", "config.json", "history.csv", "validation_metrics.json",
                         "test_metrics.json", "learning_curves.png", "HASIL.md", "examwatch_results.zip"):
                self.assertTrue((run / name).is_file(), name)
            with ZipFile(run / "examwatch_results.zip") as bundle:
                for name in ("best.pt", "config.json", "test_predictions.csv", "HASIL.md"):
                    self.assertEqual(bundle.read(name), (run / name).read_bytes())
                self.assertNotIn("last.pt", bundle.namelist())
            best = torch.load(run / "best.pt", weights_only=True)
            self.assertEqual(best["architecture"], "examwatch_cnn")
            self.assertEqual(best["outputs"], 1)
            last = torch.load(run / "last.pt", weights_only=True)
            self.assertEqual(last["epoch"], 1)
            self.assertIs(last["finished"], True)
            self.assertEqual(len(last["history"]), 2)
            self.assertEqual(set(last), CHECKPOINT_KEYS)
            self.assertEqual(json.loads((run / "config.json").read_text(encoding="utf-8"))["architecture"],
                             "examwatch_cnn")

            with mock.patch("torch.cuda.is_available", return_value=False):
                pipeline.train({**config, "output_dir": str(tmp / "resumed"),
                                    "resume_from": str(tmp / "epoch1.pt")})
            resumed = torch.load(tmp / "resumed" / "last.pt", weights_only=True)
            self.assertEqual(len(resumed["history"]), 2)
            for key in ("train_loss", "validation_loss", "learning_rate"):
                self.assertAlmostEqual(resumed["history"][1][key], last["history"][1][key], places=5)
            with self.assertRaises(ValueError):
                pipeline.train({**config, "weights_path": "x"})


class PreprocessingTest(unittest.TestCase):
    def test_subject_output_paths(self):
        self.assertEqual(pipeline.output_paths(Path("data"), "subject1"), (
            Path("data/subject1/frames"),
            Path("data/subject1/manifest.csv"),
            Path("data/subject1/preview.jpg"),
        ))

    def test_mmss_and_interval_boundaries(self):
        self.assertEqual(pipeline.mmss("0135"), 95)
        self.assertEqual(pipeline.mmss("1316"), 796)
        for bad in ("0160", "1:35", "abc", "09"):
            with self.assertRaises(ValueError):
                pipeline.mmss(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gt.txt"
            path.write_text("0135 0204 1\n0200 0205 2\n", encoding="utf-8")
            intervals = pipeline.read_intervals(path)
            self.assertEqual(pipeline.label_at(94, intervals), 0)
            self.assertEqual(pipeline.label_at(95, intervals), 1)
            self.assertEqual(pipeline.label_at(124, intervals), 1)
            self.assertEqual(pipeline.label_at(125, intervals), 0)

    def test_empty_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gt.txt"
            path.write_text("", encoding="utf-8")
            self.assertEqual(pipeline.label_at(100, pipeline.read_intervals(path)), 0)


if __name__ == "__main__":
    unittest.main()
