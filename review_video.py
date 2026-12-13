"""Measure offline video-to-flag processing on the machine running this command."""

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import psutil
import torch
from PIL import Image
from torchvision import transforms


def read_runtime_rule(artifact):
    rule = json.loads(artifact.with_suffix('.json').read_text(encoding='utf-8'))
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != rule['artifact_sha256']:
        raise ValueError('The runtime artifact does not match the frozen validation rule')
    if rule['smoothing'] != 'causal' or rule['fps'] != 1:
        raise ValueError('Unsupported sampling or smoothing rule')
    if type(rule.get('motion_input', False)) is not bool:
        raise ValueError('motion_input must be boolean')
    return rule


def extract_frames(video, folder, frame_width, *, uploaded=False):
    # A renamed playlist must not make FFmpeg fetch files or URLs while probing an upload.
    input_options = ['-protocol_whitelist', 'file', '-format_whitelist', 'avi,mov,matroska,webm'] if uploaded else []
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', *input_options, '-i', str(video), '-an',
                    '-vf', f'fps=1:start_time=0,scale={frame_width}:-2', '-q:v', '3',
                    '-start_number', '0', str(folder / 'frame_%06d.jpg')], check=True, capture_output=True)
    paths = sorted(folder.glob('frame_*.jpg'))
    if not paths:
        raise ValueError('Video produced no frames at 1 FPS')
    return paths


def frame_scores(model, paths, rule):
    transform = transforms.Compose([transforms.Resize((rule['height'], rule['width']), antialias=True),
                                    transforms.ToTensor(), transforms.Normalize(rule['mean'], rule['std'])])
    dtype = {'fp16': torch.float16, 'fp32': torch.float32}[rule['dtype']]
    previous_gray = None
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as image:
                frame = transform(image.convert('RGB'))
            if rule.get('motion_input', False):
                gray = transforms.functional.rgb_to_grayscale(frame)
                delta = torch.zeros_like(gray) if previous_gray is None else (gray - previous_gray).abs() * 0.5
                frame = torch.cat((frame, delta))
                previous_gray = gray
            yield torch.sigmoid(model(frame.unsqueeze(0).to(dtype)).float()).item()


def flag_scores(scores, window, threshold):
    prefix = deque([0.0], maxlen=window + 1)
    for score in scores:
        prefix.append(prefix[-1] + score)
        mean = (prefix[-1] - prefix[0]) / (len(prefix) - 1)
        yield mean >= threshold


def benchmark(artifact, video, target):
    rule = read_runtime_rule(artifact)
    process = psutil.Process()
    peak = process.memory_info().rss
    done = threading.Event()

    def sample_memory():
        nonlocal peak
        while not done.is_set():
            rss = process.memory_info().rss
            for child in process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, rss)
            done.wait(0.02)

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    frames = flagged = 0
    start = time.perf_counter()
    cpu_start = time.process_time()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = torch.jit.load(str(artifact), map_location='cpu').eval()
        with tempfile.TemporaryDirectory() as tmp:
            paths = extract_frames(video, Path(tmp), rule['frame_width'])
            for flag in flag_scores(frame_scores(model, paths, rule), rule['window_sec'], rule['threshold']):
                flagged += int(flag)
                frames += 1
    finally:
        done.set()
        monitor.join()
        torch.set_num_threads(threads)
    wall = time.perf_counter() - start
    return dict(target=target, machine=platform.machine(), os=platform.system(), dtype=rule['dtype'],
                frames=frames, flagged_seconds=flagged, wall_seconds=wall, offline_ms_per_frame=1000 * wall / frames,
                python_cpu_percent_of_one_core=100 * (time.process_time() - cpu_start) / wall,
                sampled_peak_process_tree_mib=peak / 2**20, rss_sampling_ms=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('--target', required=True, help='Measured device, e.g. host-Ryzen7 or Raspberry-Pi-5')
    args = parser.parse_args()
    print(json.dumps(benchmark(args.artifact, args.video, args.target), indent=2, allow_nan=False))
