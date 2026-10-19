"""Local training: run python python/train.py from the project root."""

# %% Imports and configuration
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score,
)


ACTORS = tuple(f"subject{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 20, 21, 22, 23, 24))
REAL_EXAM = tuple(f"subject{i}" for i in (10, 11, 12, 13, 14, 15, 16, 18, 19))
LABELS = {"0": "outside_annotated_interval", "1": "inside_annotated_interval"}
DEFAULT_CONFIG = {
    "data_dir": "data", "output_dir": "runs/mobilenet_v3_small",
    "image_size": 224, "batch_size": 32, "warmup_epochs": 3,
    "finetune_epochs": 15, "patience": 4, "seed": 42,
    "workers": 0 if os.name == "nt" else 2,
    "weights_path": None, "resume_from": None,
}
LEARNING_RATES = {"warmup_head": 1e-3, "finetune_head": 1e-4, "backbone": 1e-5}


# %% Manifest validation and subject split
def load_rows(data_dir):
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Data directory not found: {root}")
    rows, digest = [], hashlib.sha256()
    manifests = sorted(root.glob("subject*/manifest.csv"))
    if not manifests:
        raise ValueError(f"No subject*/manifest.csv under {root}; use extracted frames, not raw AVI files")
    for manifest in manifests:
        subject = manifest.parent.name
        digest.update(manifest.relative_to(root).as_posix().encode())
        digest.update(manifest.read_bytes())
        with manifest.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            required = {"subject_id", "video_name", "frame_path", "timestamp_sec", "label"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing manifest columns: {manifest}")
            count, video_names = 0, set()
            for second, row in enumerate(reader):
                expected = f"{subject}/frames/frame_{second:06d}.jpg"
                if (None in row or any(row[field] is None for field in required)
                        or row["subject_id"] != subject or row["timestamp_sec"] != str(second)
                        or row["frame_path"] != expected or row["label"] not in ("0", "1")
                        or not row["video_name"].endswith("1.avi")):
                    raise ValueError(f"Invalid subject, timestamp, frame path, video or label: {manifest}:{second + 2}")
                path = (root / expected).resolve()
                if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing, empty or out-of-root image: {expected}")
                video_names.add(row["video_name"])
                rows.append({**row, "timestamp_sec": second, "label": int(row["label"])})
                count += 1
            if not count or len(video_names) != 1:
                raise ValueError(f"Expected non-empty manifest for one webcam video: {manifest}")
    return rows, digest.hexdigest()


def split_subjects(subject_ids, seed):
    expected = set(ACTORS + REAL_EXAM)
    if set(subject_ids) != expected:
        raise ValueError(f"Expected all 24 OEP subjects; missing={sorted(expected - set(subject_ids))}, "
                         f"unexpected={sorted(set(subject_ids) - expected)}")
    actors, real = list(ACTORS), list(REAL_EXAM)
    rng = random.Random(seed)
    rng.shuffle(actors)
    rng.shuffle(real)
    split = {
        "train": actors[:9] + real[:5],
        "validation": actors[9:11] + real[5:7],
        "test": actors[11:] + real[7:],
    }
    flat = [subject for group in split.values() for subject in group]
    assert len(flat) == len(set(flat)) == 24
    return {name: sorted(group, key=lambda s: int(s[7:])) for name, group in split.items()}


def partition_rows(rows, split):
    partitions = {name: [row for row in rows if row["subject_id"] in subjects]
                  for name, subjects in split.items()}
    for name, items in partitions.items():
        if {row["label"] for row in items} != {0, 1}:
            raise ValueError(f"{name} must contain both classes")
        positive = sum(row["label"] for row in items)
        print(f"{name}: {len(split[name])} subjects, {len(items)} frames, "
              f"{positive} positive ({positive / len(items):.1%})", flush=True)
    return partitions


# %% Images and data loaders
class SquarePad:
    def __call__(self, image):
        width, height = image.size
        side = max(width, height)
        left, top = (side - width) // 2, (side - height) // 2
        return ImageOps.expand(image, (left, top, side - width - left, side - height - top),
                               fill=(124, 116, 104))


def image_transform(size, training=False):
    steps = [SquarePad(), transforms.Resize((size, size), antialias=True)]
    if training:
        steps.append(transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1))
    return transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


class OEPFrames(Dataset):
    def __init__(self, root, rows, transform):
        self.root, self.rows, self.transform = Path(root), rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.root / row["frame_path"]
        try:
            with Image.open(path) as image:
                image = self.transform(image.convert("RGB"))
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot decode image {path}: {error}") from error
        return image, torch.tensor(row["label"], dtype=torch.float32)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(root, rows, config, training=False, generator=None):
    return DataLoader(
        OEPFrames(root, rows, image_transform(config["image_size"], training)),
        batch_size=config["batch_size"], shuffle=training,
        num_workers=config["workers"], pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker, generator=generator,
    )


# %% Model and binary metrics
def make_model(weights_path=None, resume=False):
    # ponytail: predictions use one frame; add temporal windows after evaluating this baseline.
    weights = None if weights_path or resume else models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    if weights_path and not resume:
        path = Path(weights_path)
        if not path.is_file():
            raise ValueError(f"Pretrained weights not found: {path}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


def best_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if not len(thresholds):
        raise ValueError("Cannot select a threshold without validation scores")
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def binary_metrics(labels, scores, threshold):
    predictions = np.asarray(scores) >= threshold
    both_classes = len(set(labels)) == 2
    precision, recall, _ = precision_recall_curve(labels, scores) if both_classes else ([], [], [])
    return {
        "frames": len(labels), "positives": int(np.sum(labels)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_positive": float(precision_score(labels, predictions, zero_division=0)),
        "recall_positive": float(recall_score(labels, predictions, zero_division=0)),
        "f1_positive": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)) if both_classes else None,
        "pr_auc": float(auc(recall, precision)) if both_classes else None,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def one_epoch(model, loader, criterion, device, optimizer=None, scaler=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if training and frozen:
        model.features.eval()  # Keep pretrained batch-normalization statistics during warmup.
    total_loss, labels, scores = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images).flatten()
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; training stopped without overwriting the last checkpoint")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(targets)
            if not training:
                labels.extend(targets.detach().cpu().int().tolist())
                scores.extend(torch.sigmoid(logits.detach().float()).cpu().tolist())
    return total_loss / len(loader.dataset), labels, scores


# %% Result files and plots
def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]
    for key in ("train_loss", "validation_loss"):
        axes[0].plot(epochs, [row[key] for row in history], label=key)
    axes[0].set(xlabel="Epoch", ylabel="Weighted BCE loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["validation_f1"] for row in history], label="Validation positive F1")
    axes[1].set(xlabel="Epoch", ylabel="F1", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_evaluation(name, model, loader, rows, criterion, device, threshold, output):
    loss, labels, scores = one_epoch(model, loader, criterion, device)
    metrics = binary_metrics(labels, scores, threshold)
    metrics["weighted_bce_loss"] = loss
    metrics["per_subject"] = {}
    for subject in sorted({row["subject_id"] for row in rows}, key=lambda s: int(s[7:])):
        indices = [i for i, row in enumerate(rows) if row["subject_id"] == subject]
        metrics["per_subject"][subject] = binary_metrics(
            [labels[i] for i in indices], [scores[i] for i in indices], threshold)
    metrics["mean_subject_f1"] = float(np.mean([
        item["f1_positive"] for item in metrics["per_subject"].values()]))
    write_json(output / f"{name}_metrics.json", metrics)
    predictions = [{
        "subject_id": row["subject_id"], "frame_path": row["frame_path"],
        "timestamp_sec": row["timestamp_sec"], "label": label,
        "score": score, "prediction": int(score >= threshold),
    } for row, label, score in zip(rows, labels, scores)]
    write_csv(output / f"{name}_predictions.csv", predictions)
    mistakes = [row for row in predictions if row["label"] != row["prediction"]]
    write_csv(output / f"{name}_errors.csv", mistakes)
    fig, ax = plt.subplots(figsize=(5, 4))
    matrix = np.asarray(metrics["confusion_matrix"])
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Prediction", ylabel="Ground truth",
           title=f"{name}: outside / inside annotated interval")
    fig.tight_layout()
    fig.savefig(output / f"{name}_confusion_matrix.png", dpi=140)
    plt.close(fig)
    print(f"{name}: F1={metrics['f1_positive']:.4f}, recall={metrics['recall_positive']:.4f}, "
          f"precision={metrics['precision_positive']:.4f}", flush=True)
    return metrics


# %% Training orchestration and resumable checkpoints
def train(config):
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    config = {**DEFAULT_CONFIG, **config}
    for key in ("image_size", "batch_size", "finetune_epochs", "patience"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("warmup_epochs", "workers", "seed"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    if config["image_size"] < 64:
        raise ValueError("image_size must be at least 64 for this training pipeline")
    if config["seed"] >= 2 ** 32:
        raise ValueError("seed must be smaller than 2**32")
    config["data_dir"] = str(Path(config["data_dir"]).resolve())
    config["output_dir"] = str(Path(config["output_dir"]).resolve())
    for key in ("weights_path", "resume_from"):
        config[key] = str(Path(config[key]).resolve()) if config[key] else None
    output = Path(config["output_dir"])
    data_root = Path(config["data_dir"])
    if output == data_root or output.is_relative_to(data_root):
        raise ValueError("Output must be outside the input data directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        if not config["resume_from"] or Path(config["resume_from"]) != output / "last.pt":
            raise FileExistsError("Output is not empty; use a new output folder or resume its last.pt")

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; labels: {LABELS}", flush=True)
    print("Label 0 is outside the annotations, not proof of non-cheating. Webcam-only visibility is unverified.", flush=True)
    rows, manifest_sha256 = load_rows(data_root)
    split = split_subjects({row["subject_id"] for row in rows}, config["seed"])
    partitions = partition_rows(rows, split)
    resume = torch.load(config["resume_from"], map_location="cpu", weights_only=True) if config["resume_from"] else None
    if resume:
        if resume["manifest_sha256"] != manifest_sha256 or resume["splits"] != split:
            raise ValueError("Resume checkpoint uses different manifests or subject splits")
        for key in DEFAULT_CONFIG:
            if key not in ("data_dir", "output_dir", "weights_path", "resume_from") and resume["config"][key] != config[key]:
                raise ValueError(f"Resume configuration differs for {key}")

    generator = torch.Generator().manual_seed(config["seed"])
    loaders = {name: make_loader(data_root, items, config, name == "train", generator)
               for name, items in partitions.items()}
    positives = sum(row["label"] for row in partitions["train"])
    pos_weight = (len(partitions["train"]) - positives) / positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    model = make_model(config["weights_path"], resume=resume is not None).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": LEARNING_RATES["backbone"]},
        {"params": model.classifier.parameters(), "lr": LEARNING_RATES["warmup_head"]},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, start, bad_epochs = [], 0, 0
    best_f1, best_loss, best_epoch, threshold, best_model = -1.0, math.inf, 0, 0.5, None
    total_epochs = config["warmup_epochs"] + config["finetune_epochs"]
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if resume["scaler"] and device.type == "cuda":
            scaler.load_state_dict(resume["scaler"])
        history, bad_epochs = resume["history"], resume["bad_epochs"]
        best_f1, best_loss, best_epoch = resume["best_f1"], resume["best_loss"], resume["best_epoch"]
        threshold, best_model = resume["threshold"], resume["best_model"]
        start = total_epochs if resume["finished"] else resume["epoch"] + 1
        torch.set_rng_state(resume["torch_rng"])
        generator.set_state(resume["loader_rng"])
        if device.type == "cuda" and len(resume["cuda_rng"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(resume["cuda_rng"])

    output.mkdir(parents=True, exist_ok=True)
    versions = {package: version(package) for package in
                ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "matplotlib")}
    versions.update({"python": sys.version, "cuda": torch.version.cuda, "device": str(device)})
    if device.type == "cuda":
        versions["gpu"] = torch.cuda.get_device_name()
    write_json(output / "config.json", {
        **config, "learning_rates": LEARNING_RATES, "weight_decay": 1e-4,
        "labels": LABELS, "manifest_sha256": manifest_sha256,
        "positive_weight": pos_weight, "versions": versions,
        "preprocessing": {"rgb": True, "square_padding": [124, 116, 104],
                          "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    })
    write_json(output / "splits.json", split)
    summary = []
    for name, items in partitions.items():
        for subject in split[name]:
            subject_rows = [row for row in items if row["subject_id"] == subject]
            summary.append({"split": name, "subject_id": subject,
                            "group": "actor" if subject in ACTORS else "real_exam",
                            "frames": len(subject_rows), "positives": sum(row["label"] for row in subject_rows)})
    write_csv(output / "data_summary.csv", summary)

    for epoch in range(start, total_epochs):
        frozen = epoch < config["warmup_epochs"]
        model.features.requires_grad_(not frozen)
        optimizer.param_groups[1]["lr"] = LEARNING_RATES["warmup_head" if frozen else "finetune_head"]
        train_loss, _, _ = one_epoch(model, loaders["train"], criterion, device, optimizer, scaler, frozen)
        val_loss, val_labels, val_scores = one_epoch(model, loaders["validation"], criterion, device)
        candidate_threshold = best_threshold(val_labels, val_scores)
        metrics = binary_metrics(val_labels, val_scores, candidate_threshold)
        val_f1 = metrics["f1_positive"]
        history.append({"epoch": epoch + 1, "stage": "head" if frozen else "finetune",
                        "train_loss": train_loss, "validation_loss": val_loss,
                        "validation_f1": val_f1, "validation_ap": metrics["average_precision"],
                        "validation_threshold": candidate_threshold})
        improved = val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_loss)
        if improved:
            best_f1, best_loss, best_epoch, threshold = val_f1, val_loss, epoch + 1, candidate_threshold
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        elif not frozen:
            bad_epochs += 1
        finished = epoch + 1 == total_epochs or bad_epochs >= config["patience"]
        save_checkpoint(output / "last.pt", {
            "epoch": epoch, "finished": finished, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "bad_epochs": bad_epochs, "config": config,
            "manifest_sha256": manifest_sha256, "splits": split,
            "best_f1": best_f1, "best_loss": best_loss, "best_epoch": best_epoch,
            "threshold": threshold, "best_model": best_model,
            "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        })
        write_csv(output / "history.csv", history)
        print(f"Epoch {epoch + 1}/{total_epochs}: train_loss={train_loss:.4f}, "
              f"validation_loss={val_loss:.4f}, F1={val_f1:.4f}, threshold={candidate_threshold:.4f}", flush=True)
        if finished:
            break

    model.load_state_dict(best_model)
    save_checkpoint(output / "best.pt", {
        "model": best_model, "architecture": "mobilenet_v3_small", "outputs": 1,
        "best_epoch": best_epoch, "validation_f1": best_f1, "threshold": threshold,
        "config": config, "splits": split, "manifest_sha256": manifest_sha256, "labels": LABELS,
    })
    write_csv(output / "history.csv", history)
    plot_history(history, output / "learning_curves.png")
    save_evaluation("validation", model, loaders["validation"], partitions["validation"],
                    criterion, device, threshold, output)
    # Test is evaluated only after checkpoint and threshold have been selected on validation.
    test_metrics = save_evaluation("test", model, loaders["test"], partitions["test"],
                                   criterion, device, threshold, output)
    print(f"Best epoch: {best_epoch}; results saved to {output}", flush=True)
    return {"output_dir": str(output), "best_epoch": best_epoch, "test": test_metrics}


# %% Local command line
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in DEFAULT_CONFIG.items():
        kind = int if type(default) is int else str
        parser.add_argument("--" + key.replace("_", "-"), default=default, type=kind)
    train(vars(parser.parse_args()))


if __name__ == "__main__":
    main()
