import csv
import json
import subprocess
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'kaggle results' / 'version 3' / 'examwatch_lite' / 'oep_v3'
METRICS_ARCHIVE = ROOT / 'archive' / 'results' / 'version_3'
MODELS = {
    'examwatch_cnn': 'ExamWatch CNN',
    'mobilenet_v3_small_imagenet': 'MobileNetV3-Small',
}
VALIDATION_SUBJECTS = ('subject4', 'subject5', 'subject11', 'subject18')
# (awal, akhir eksklusif, detik contoh), seperti bagian 4 notebook.
EXAMPLES = {
    'subject3': ((88, 96, 95), (96, 108, 107)),
    'subject12': ((6, 14, 13), (14, 23, 18)),
    'subject6': ((336, 344, 340), (312, 321, 316)),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive_metrics():
    for root in (ARCHIVE, METRICS_ARCHIVE):
        paths = {name: root / model / 'validation_metrics.json' for model, name in MODELS.items()}
        if all(path.is_file() for path in paths.values()):
            return {name: read_json(path) for name, path in paths.items()}, root
    raise FileNotFoundError('Berkas validation_metrics.json untuk kedua model tidak ditemukan.')


def archive_predictions(subject):
    tracks = {}
    for model, name in MODELS.items():
        path = ARCHIVE / model / 'validation_predictions.csv'
        with path.open(newline='', encoding='utf-8-sig') as source:
            reader = csv.DictReader(source)
            if not {'subject_id', 'timestamp_sec', 'label', 'prediction'} <= set(reader.fieldnames or []):
                raise ValueError(f'Kolom prediksi tidak lengkap untuk {name}.')
            rows = sorted((int(row['timestamp_sec']), int(row['label']), int(row['prediction']))
                          for row in reader if row['subject_id'] == subject)
        if not rows or any(second != i or label not in (0, 1) or flag not in (0, 1)
                           for i, (second, label, flag) in enumerate(rows)):
            raise ValueError(f'Detik atau label prediksi {name} tidak valid untuk {subject}.')
        labels = [label for _, label, _ in rows]
        if tracks.setdefault('Anotasi OEP', labels) != labels:
            raise ValueError(f'Detik atau label OEP kedua model tidak cocok untuk {subject}.')
        tracks[name] = [flag for _, _, flag in rows]
    return tracks


def intervals(flags, start=0):
    for flagged, group in groupby(flags):
        end = start + sum(1 for _ in group)
        if flagged:
            yield start, end
        start = end


def count_flags(labels, flags):
    pairs = list(zip(labels, flags, strict=True))
    return (
        sum(label and flag for label, flag in pairs),
        sum(label and not flag for label, flag in pairs),
        sum(not label and flag for label, flag in pairs),
    )


def webcam_videos():
    videos = {}
    for root in (ROOT / 'dataset', ROOT / 'dataset' / 'OEP database'):
        for folder in sorted(root.glob('subject*')):
            if not folder.name.removeprefix('subject').isdigit():
                continue
            matches = sorted(folder.glob('*1.avi'))
            if len(matches) == 1 and matches[0].is_file():
                videos.setdefault(folder.name, matches[0])
    return dict(sorted(videos.items(), key=lambda item: int(item[0][7:])))


def read_annotations(path):
    def mmss(value):
        if len(value) < 3 or not value.isascii() or not value.isdigit() or int(value[-2:]) >= 60:
            raise ValueError(f'Waktu MMSS tidak valid: {value!r}.')
        return int(value[:-2]) * 60 + int(value[-2:])

    annotations = []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            begin, end, code = line.split()
            start, stop = mmss(begin), mmss(end)
            if start >= stop:
                raise ValueError
        except ValueError as error:
            raise ValueError(f'{path.name} baris {number}: rentang anotasi tidak valid.') from error
        annotations.append((start, stop, code))
    return annotations


def codes_at(annotations, second):
    return sorted({code for start, end, code in annotations if start <= second < end})


def ffmpeg(*args):
    try:
        result = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *args], capture_output=True, check=True)
    except FileNotFoundError as error:
        raise ValueError('FFmpeg tidak ditemukan. Pasang FFmpeg dan tambahkan ke PATH.') from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode(errors='replace').strip().splitlines()
        raise ValueError(f'FFmpeg gagal memproses video. {message[-1] if message else ""}') from error
    return result.stdout


def make_clip(video, start, end):
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / 'clip.mp4'
        ffmpeg('-ss', str(start), '-i', str(video), '-t', str(end - start), '-map', '0:v:0', '-an',
               '-vf', 'scale=480:-2', '-c:v', 'libx264', '-preset', 'fast', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(target))
        return target.read_bytes()


def example_pair(video, subject):
    annotations = read_annotations(video.with_name('gt.txt'))
    examples = []
    for label, (start, end, second) in enumerate(EXAMPLES[subject]):
        if any(bool(codes_at(annotations, t)) != label for t in range(start, end)):
            raise ValueError(f'Label di gt.txt tidak cocok dengan rentang contoh {subject}.')
        clip = make_clip(video, start, end)
        frame = ffmpeg('-i', str(video), '-an', '-vf',
                       f'fps=1:start_time=0,scale=320:-2,select=eq(n\\,{second})', '-frames:v', '1',
                       '-q:v', '3', '-c:v', 'mjpeg', '-f', 'image2pipe', 'pipe:1')
        if not frame:
            raise ValueError(f'Video tidak memiliki frame contoh pada detik {second}.')
        examples.append((clip, frame, ', '.join(codes_at(annotations, second))))
    return examples


def infer(video, uploaded=None):
    import torch
    from torchvision.models import mobilenet_v3_small

    from review_video import extract_frames, flag_scores, frame_scores, read_runtime_rule

    cnn_dir, mobile_dir = (ARCHIVE / model for model in MODELS)
    artifact = cnn_dir / 'examwatch_fp32.ts'
    cnn_rule = read_runtime_rule(artifact)
    config = read_json(mobile_dir / 'config.json')
    metrics = read_json(mobile_dir / 'validation_metrics.json')
    preprocessing = config['preprocessing']
    if config['protocol'] != metrics['protocol'] or preprocessing['frames_per_second'] != cnn_rule['fps']:
        raise ValueError('Aturan validasi kedua artefak tidak kompatibel untuk pengambilan frame yang sama.')
    mobile_rule = dict(height=config['image_height'], width=config['image_width'], dtype='fp32',
                       mean=preprocessing['mean'], std=preprocessing['std'],
                       window_sec=metrics['smoothing_window_sec'], threshold=metrics['threshold'])
    checkpoint = torch.load(mobile_dir / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['protocol'] != metrics['protocol'] or checkpoint['architecture'] != config['architecture']:
        raise ValueError('Checkpoint MobileNet tidak cocok dengan konfigurasi validasi.')
    cnn = torch.jit.load(str(artifact), map_location='cpu').eval()
    mobile = mobilenet_v3_small(weights=None)
    mobile.classifier[-1] = torch.nn.Linear(mobile.classifier[-1].in_features, 1)
    mobile.load_state_dict(checkpoint['model'])
    mobile.eval()

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if uploaded is not None:
            video = folder / 'video'
            video.write_bytes(uploaded.getbuffer())
        paths = extract_frames(video, folder, cnn_rule['frame_width'], uploaded=uploaded is not None)
        return {
            name: list(flag_scores(frame_scores(model, paths, rule), rule['window_sec'], rule['threshold']))
            for name, model, rule in zip(MODELS.values(), (cnn, mobile), (cnn_rule, mobile_rule), strict=True)
        }
