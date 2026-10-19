"""Extract and label OEP frames: run python python/extract_frames.py from the project root."""

import argparse
import csv
import json
import subprocess
from pathlib import Path


FIELDS = ("subject_id", "video_name", "frame_path", "timestamp_sec", "label")


def mmss(value):
    if len(value) < 3 or not value.isascii() or not value.isdigit() or int(value[-2:]) >= 60:
        raise ValueError(f"Invalid MMSS timestamp: {value!r}")
    return int(value[:-2]) * 60 + int(value[-2:])


def read_intervals(path):
    intervals = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"{path}:{number}: expected start, end, code")
            start, end = mmss(parts[0]), mmss(parts[1])
            if start >= end:
                raise ValueError(f"{path}:{number}: end must be later than start")
            intervals.append((start, end))
    return intervals  # An empty gt.txt is valid: all sampled frames receive label 0.


def video_duration(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def label_at(second, intervals):
    return int(any(start <= second < end for start, end in intervals))


def make_preview(rows, frames_dir, intervals, destination):
    from PIL import Image, ImageDraw

    last = len(rows) - 1
    wanted = {0, last, *(round(last * i / 5) for i in range(1, 5))}
    for start, end in sorted(intervals)[:3]:
        wanted.update((start - 1, start, end - 1, end))
    selected = [rows[i] for i in sorted(wanted) if 0 <= i <= last]
    width, height = 240, 210
    sheet = Image.new("RGB", (width * 3, height * ((len(selected) + 2) // 3)), "white")
    draw = ImageDraw.Draw(sheet)
    for position, row in enumerate(selected):
        with Image.open(frames_dir / Path(row["frame_path"]).name) as image:
            image = image.convert("RGB")
            image.thumbnail((width, 180))
            x, y = position % 3 * width, position // 3 * height
            sheet.paste(image, (x, y))
        draw.text((x + 4, y + 183), f'{row["timestamp_sec"]}s  label={row["label"]}', fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, quality=90)


def output_paths(output, subject):
    return (
        output / subject / "frames",
        output / subject / "manifest.csv",
        output / subject / "preview.jpg",
    )


def completed(output, subject, video, intervals, duration):
    frames_dir, manifest, preview = output_paths(output, subject)
    if not frames_dir.is_dir() or not manifest.is_file() or not preview.is_file():
        return False
    try:
        with manifest.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != FIELDS:
                return False
            count = 0
            for count, row in enumerate(reader, 1):
                second = count - 1
                name = f"frame_{second:06d}.jpg"
                if (row["subject_id"] != subject or row["video_name"] != video.name
                    or row["frame_path"] != (Path(subject) / "frames" / name).as_posix()
                    or row["timestamp_sec"] != str(second)
                    or row["label"] != str(label_at(second, intervals))
                    or not (frames_dir / name).is_file() or (frames_dir / name).stat().st_size == 0):
                    return False
        return (count > 0 and abs(count - duration) <= 1
                and sum(1 for _ in frames_dir.glob("frame_*.jpg")) == count
                and preview.stat().st_size > 0)
    except (OSError, UnicodeError, csv.Error, KeyError):
        return False


def process_subject(folder, output):
    subject = folder.name
    gt = folder / "gt.txt"
    videos = sorted(folder.glob("*1.avi"))
    if not gt.is_file() or len(videos) != 1:
        raise ValueError(f"Expected gt.txt and exactly one webcam *1.avi; found {len(videos)} videos")
    video = videos[0]
    intervals = read_intervals(gt)
    duration = video_duration(video)
    if not 0 < duration or any(end > duration for _, end in intervals):
        raise ValueError("Invalid duration or annotation beyond video; verify MMSS timestamps")
    frames_dir, manifest, preview = output_paths(output, subject)
    if completed(output, subject, video, intervals, duration):
        print(f"{subject}: already complete, skipped", flush=True)
        return "skipped"
    if any(path.exists() for path in (frames_dir, manifest, preview)):
        raise FileExistsError("Incomplete output exists; inspect/move that subject's output before retrying")

    frames_dir.mkdir(parents=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
         "-an", "-vf", "fps=1", "-q:v", "2", "-start_number", "0", str(frames_dir / "frame_%06d.jpg")],
        check=True,
    )
    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if not frames or abs(len(frames) - duration) > 1:
        raise RuntimeError(f"Unexpected frame count: {len(frames)} for {duration:.2f}s video")
    rows = []
    for second, frame in enumerate(frames):
        if frame.name != f"frame_{second:06d}.jpg" or frame.stat().st_size == 0:
            raise RuntimeError(f"Missing, empty or non-contiguous frame: {frame}")
        rows.append({
            "subject_id": subject,
            "video_name": video.name,
            "frame_path": (Path(subject) / "frames" / frame.name).as_posix(),
            "timestamp_sec": second,
            "label": label_at(second, intervals),
        })
    make_preview(rows, frames_dir, intervals, preview)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{subject}: {len(rows)} frames ({sum(row['label'] for row in rows)} labeled 1)", flush=True)
    return "processed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Folder containing subject1, subject2, ...")
    parser.add_argument("--output", type=Path, default=Path("data"), help="Output root")
    args = parser.parse_args()
    if not args.dataset.is_dir():
        parser.error(f"Dataset directory not found: {args.dataset}")
    folders = sorted((p for p in args.dataset.glob("subject*") if p.is_dir()),
                     key=lambda p: (int(p.name[7:]) if p.name[7:].isdigit() else float("inf"), p.name))
    if not folders:
        parser.error(f"No subject folders found in {args.dataset}")
    counts = {"processed": 0, "skipped": 0, "failed": 0}
    for folder in folders:
        try:
            counts[process_subject(folder, args.output)] += 1
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            counts["failed"] += 1
            print(f"{folder.name}: FAILED: {error}", flush=True)
    print(f"Done: {counts['processed']} processed, {counts['skipped']} skipped, {counts['failed']} failed")
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
