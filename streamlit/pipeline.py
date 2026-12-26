import csv
import hashlib
import json
import subprocess
from collections import deque
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
ARCHIVE = ASSETS / 'validasi'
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
SPLITS = ('train', 'validation', 'test')
# Nama kelas dan cuplikan (peserta, awal, akhir eksklusif) mengikuti notebook EDA, bagian 1 dan 13.
LABEL_NAMES = {'0': 'Di luar anotasi', '1': 'Buku / catatan', '2': 'Percakapan', '3': 'Internet',
               '5': 'Ponsel / perangkat lain', '6': 'Kode 6 (belum terverifikasi)', 'overlap': 'Overlap'}
CLASS_CLIPS = {'0': (22, 501, 509), '1': (3, 365, 373), '2': (13, 991, 999),
               '3': (8, 403, 411), '5': (9, 494, 502), '6': (7, 308, 316)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def archive_metrics():
    paths = {name: ARCHIVE / model / 'validation_metrics.json' for model, name in MODELS.items()}
    return {name: read_json(path) for name, path in paths.items()}, ARCHIVE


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
    return {subject: ASSETS / 'video_validasi' / subject / 'video.mp4' for subject in VALIDATION_SUBJECTS
            if (ASSETS / 'video_validasi' / subject / 'video.mp4').is_file()}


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


def eda_runs():
    # Rentang detik berurutan dengan kode aktif yang sama, diringkas dari paired_manifest.csv notebook EDA.
    with (ASSETS / 'eda' / 'label_runs.csv').open(newline='', encoding='utf-8') as source:
        return [{'subject': int(row['subject']), 'split': row['split'], 'start': int(row['start']), 'end': int(row['end']),
                 'codes': row['codes'], 'label': 'overlap' if '+' in row['codes'] else row['codes']}
                for row in csv.DictReader(source)]


def label_seconds(runs):
    totals = {split: dict.fromkeys(LABEL_NAMES, 0) for split in SPLITS}
    for row in runs:
        totals[row['split']][row['label']] += row['end'] - row['start']
    return totals


def class_clip(code):
    subject, start, end = CLASS_CLIPS[code]
    return ASSETS / 'eda' / f'class{code}_subject{subject}_{start}-{end}.mp4'


def ffmpeg(*args):
    try:
        result = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *args], capture_output=True, check=True)
    except FileNotFoundError as error:
        raise ValueError('FFmpeg tidak ditemukan. Pasang FFmpeg dan tambahkan ke PATH.') from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode(errors='replace').strip().splitlines()
        raise ValueError(f'FFmpeg gagal memproses video. {message[-1] if message else ""}') from error
    return result.stdout


def example_pair(subject):
    folder = ASSETS / 'contoh_oep' / subject
    metadata = read_json(folder / 'metadata.json')
    if len(metadata) != 2 or any((row['start'], row['end'], row['frame']) != expected
                                  for row, expected in zip(metadata, EXAMPLES[subject], strict=True)):
        raise ValueError(f'Metadata contoh {subject} tidak cocok.')
    return [((folder / f'label{label}.mp4').read_bytes(), (folder / f'label{label}.jpg').read_bytes(), row['codes'])
            for label, row in enumerate(metadata)]


def frame_scores(model, paths, rule):
    import torch
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([transforms.Resize((rule['height'], rule['width']), antialias=True),
                                    transforms.ToTensor(), transforms.Normalize(rule['mean'], rule['std'])])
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
            yield torch.sigmoid(model(frame.unsqueeze(0)).float()).item()


def flag_scores(scores, window, threshold):
    prefix = deque([0.0], maxlen=window + 1)
    for score in scores:
        prefix.append(prefix[-1] + score)
        yield (prefix[-1] - prefix[0]) / (len(prefix) - 1) >= threshold


def infer(video, uploaded=None):
    import torch
    from torchvision.models import mobilenet_v3_small

    cnn_dir, mobile_dir = (ASSETS / 'model' / model for model in MODELS)
    artifact = cnn_dir / 'examwatch_fp32.ts'
    cnn_rule = read_json(artifact.with_suffix('.json'))
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != cnn_rule['artifact_sha256']:
        raise ValueError('Bobot CNN tidak cocok dengan aturan validasi.')
    if cnn_rule['smoothing'] != 'causal' or cnn_rule['fps'] != 1 or cnn_rule['dtype'] != 'fp32':
        raise ValueError('Aturan CNN tidak didukung.')
    if type(cnn_rule.get('motion_input', False)) is not bool:
        raise ValueError('Pengaturan input gerak CNN tidak valid.')
    config = read_json(mobile_dir / 'config.json')
    metrics = read_json(ARCHIVE / 'mobilenet_v3_small_imagenet' / 'validation_metrics.json')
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
        options = ['-protocol_whitelist', 'file', '-format_whitelist', 'avi,mov,matroska,webm'] if uploaded is not None else []
        ffmpeg(*options, '-i', str(video), '-an', '-vf', f"fps=1:start_time=0,scale={cnn_rule['frame_width']}:-2",
               '-q:v', '3', '-start_number', '0', str(folder / 'frame_%06d.jpg'))
        paths = sorted(folder.glob('frame_*.jpg'))
        if not paths:
            raise ValueError('Video tidak menghasilkan frame pada 1 FPS.')
        return {
            name: list(flag_scores(frame_scores(model, paths, rule), rule['window_sec'], rule['threshold']))
            for name, model, rule in zip(MODELS.values(), (cnn, mobile), (cnn_rule, mobile_rule), strict=True)
        }
