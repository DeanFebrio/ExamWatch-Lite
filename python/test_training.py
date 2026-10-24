"""CPU-only checks; synthetic images, no dataset, no downloads. Run from the project root: python python/test_training.py"""

import json
import math
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torch import nn

import train as train_module
from train import (
    ACTORS, ARCHITECTURE, DEFAULT_CONFIG, REAL_EXAM, InvertedResidual, best_threshold, binary_metrics,
    image_transform, learning_rate_at, load_rows, make_model, split_subjects,
)

PROJECT = Path(__file__).resolve().parents[1]
TRAIN_PY = PROJECT / "python" / "train.py"
NOTEBOOK = PROJECT / "notebook" / "examwatch_kaggle.ipynb"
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


def notebook_code(notebook):
    return "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")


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

    def test_model_output_shape(self):
        model = make_model().eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.randn(2, 3, 192, 192)).shape), (2, 1))
            self.assertEqual(tuple(model(torch.randn(2, 3, 64, 64)).shape), (2, 1))
        model.train()
        self.assertEqual(tuple(model(torch.randn(1, 3, 192, 192)).shape), (1, 1))

    def test_parameter_and_compute_budget(self):
        model = make_model()
        params = sum(p.numel() for p in model.parameters())
        macs = count_macs(model, 192)
        print(f"\n{ARCHITECTURE}: {params:,} parameters, {macs:,} MACs at 192x192")
        self.assertGreaterEqual(params, 300_000)
        self.assertLessEqual(params, 1_000_000)
        self.assertLess(macs, 60_000_000)
        self.assertEqual(DEFAULT_CONFIG["image_size"], 192)
        self.assertEqual(ARCHITECTURE, "examwatch_cnn")

    def test_initialization(self):
        model = make_model()
        blocks = [m for m in model.modules() if isinstance(m, InvertedResidual)]
        residual = [block for block in blocks if block.use_residual]
        self.assertEqual(len(residual), 5)
        for block in residual:
            self.assertTrue(torch.all(block.project_bn.weight == 0))
        self.assertTrue(torch.all(blocks[-1].project_bn.weight == 1))  # S6-1 has no residual.
        self.assertTrue(torch.all(model.classifier[-1].bias == 0))
        for module in model.modules():
            self.assertFalse(type(module).__module__.startswith("torchvision"))

    def test_no_pretrained_references(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for name, text in (("train.py", TRAIN_PY.read_text(encoding="utf-8")),
                           ("notebook", notebook_code(notebook))):
            for pattern in (r"torchvision\.models", r"from torchvision import[^\n]*\bmodels\b", r"mobilenet",
                            r"pretrain", r"weights_path", r"\btimm\b", r"torch\.hub",
                            r"load_state_dict_from_url", r"(?-i:_Weights\b)", r"features\.eval\(\)",
                            r"requires_grad_\("):
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), f"{name}: {pattern}")
        self.assertNotIn("weights_path", DEFAULT_CONFIG)
        self.assertNotIn("finetune_epochs", DEFAULT_CONFIG)

    def test_learning_rate_schedule(self):
        lr = [learning_rate_at(step, 10, 3, 1.0) for step in range(11)]
        self.assertAlmostEqual(lr[0], 1 / 3)
        self.assertAlmostEqual(lr[2], 1.0)
        self.assertAlmostEqual(lr[3], 1.0)
        self.assertAlmostEqual(lr[9], 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 6 / 7)))
        self.assertAlmostEqual(lr[10], 0.01)
        self.assertTrue(all(a >= b for a, b in zip(lr[3:], lr[4:])))
        self.assertAlmostEqual(learning_rate_at(0, 10, 0, 1.0), 1.0)

    def test_transforms(self):
        image = Image.new("RGB", (40, 30), (200, 30, 90))
        self.assertEqual(tuple(image_transform(64, training=True)(image).shape), (3, 64, 64))
        evaluate = image_transform(64)
        self.assertEqual(tuple(evaluate(image).shape), (3, 64, 64))
        self.assertTrue(torch.equal(evaluate(image), evaluate(image)))

    def test_notebook_matches_train(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        cells = notebook["cells"]
        for cell in cells:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell.get("id", "cell"), "exec")
        parts = re.split(r"^# %% (.+)$", TRAIN_PY.read_text(encoding="utf-8"), flags=re.M)
        sections = dict(zip(parts[1::2], parts[2::2]))
        self.assertIn("Model and binary metrics", sections)

        def lines(text):
            return [line.rstrip() for line in text.splitlines() if line.strip() and line.strip() != "import argparse"]

        for title, body in sections.items():
            if title == "Local command line":
                continue
            index = next(i for i, cell in enumerate(cells)
                         if cell["cell_type"] == "markdown" and "".join(cell["source"]).strip() == "## " + title)
            self.assertEqual(cells[index + 1]["cell_type"], "code", title)
            self.assertEqual(lines("".join(cells[index + 1]["source"])), lines(body), title)
        self.assertIn("examwatch_cnn", "".join(cells[0]["source"]))
        config_cell = next("".join(cell["source"]) for cell in cells
                           if cell["cell_type"] == "code" and "".join(cell["source"]).startswith("CONFIG = {"))
        self.assertNotIn("weights_path", config_cell)

    def test_train_smoke_and_resume(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            data = tmp / "data"
            for subject in ACTORS + REAL_EXAM:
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
            original = train_module.save_checkpoint

            def keep_first_epoch(path, value):
                original(path, value)
                if path.name == "last.pt" and value["epoch"] == 0:
                    shutil.copy(path, tmp / "epoch1.pt")

            with mock.patch("torch.cuda.is_available", return_value=False), \
                    mock.patch.object(train_module, "save_checkpoint", side_effect=keep_first_epoch):
                train_module.train(config)
            run = tmp / "run"
            for name in ("best.pt", "last.pt", "config.json", "history.csv", "validation_metrics.json",
                         "test_metrics.json", "learning_curves.png"):
                self.assertTrue((run / name).is_file(), name)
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
                train_module.train({**config, "output_dir": str(tmp / "resumed"),
                                    "resume_from": str(tmp / "epoch1.pt")})
            resumed = torch.load(tmp / "resumed" / "last.pt", weights_only=True)
            self.assertEqual(len(resumed["history"]), 2)
            for key in ("train_loss", "validation_loss", "learning_rate"):
                self.assertAlmostEqual(resumed["history"][1][key], last["history"][1][key], places=5)
            with self.assertRaises(ValueError):
                train_module.train({**config, "weights_path": "x"})


if __name__ == "__main__":
    unittest.main()
