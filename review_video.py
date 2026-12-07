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


def benchmark(artifact, video, target):
    rule = json.loads(artifact.with_suffix('.json').read_text(encoding='utf-8'))
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != rule['artifact_sha256']:
        raise ValueError('The runtime artifact does not match the frozen validation rule')
    if rule['smoothing'] != 'causal' or rule['fps'] != 1:
        raise ValueError('Unsupported sampling or smoothing rule')
    motion_input = rule.get('motion_input', False)
    if type(motion_input) is not bool:
        raise ValueError('motion_input must be boolean')
    transform = transforms.Compose([transforms.Resize((rule['height'], rule['width']), antialias=True),
                                    transforms.ToTensor(), transforms.Normalize(rule['mean'], rule['std'])])
    dtype = {'fp16': torch.float16, 'fp32': torch.float32}[rule['dtype']]
    prefix = deque([0.0], maxlen=rule['window_sec'] + 1)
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
        previous_gray = None
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            folder = Path(tmp)
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(video), '-an',
                            '-vf', f"fps=1:start_time=0,scale={rule['frame_width']}:-2", '-q:v', '3',
                            '-start_number', '0', str(folder / 'frame_%06d.jpg')], check=True)
            for path in sorted(folder.glob('frame_*.jpg')):
                with Image.open(path) as image:
                    frame = transform(image.convert('RGB'))
                if motion_input:
                    gray = transforms.functional.rgb_to_grayscale(frame)
                    delta = torch.zeros_like(gray) if previous_gray is None else (gray - previous_gray).abs() * 0.5
                    frame = torch.cat((frame, delta))
                    previous_gray = gray
                frame = frame.unsqueeze(0).to(dtype)
                prefix.append(prefix[-1] + torch.sigmoid(model(frame).float()).item())
                mean = (prefix[-1] - prefix[0]) / (len(prefix) - 1)
                flagged += int(mean >= rule['threshold'])
                frames += 1
        if not frames:
            raise ValueError('Video produced no frames at 1 FPS')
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
