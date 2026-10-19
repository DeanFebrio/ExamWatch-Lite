# ExamWatch-Lite — persiapan data

Tahap ini **hanya** mengubah video webcam [MSU Online Exam Proctoring Dataset](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset) menjadi gambar dan label. Belum ada model maupun hasil evaluasi. Jangan unggah video/gambar peserta ujian ke GitHub.

## Menjalankan di PowerShell

Pastikan struktur `dataset/subject1/gt.txt`, `dataset/subject1/*1.avi`, ..., `dataset/subject24/gt.txt`, `dataset/subject24/*1.avi` sudah tersedia. Sediakan Python 3, serta aplikasi **FFmpeg dan FFprobe** di PATH (`ffmpeg -version` dan `ffprobe -version`). Aktifkan `.venv` bila sudah ada; lalu dari folder proyek:

```powershell
python -m pip install -r requirements.txt
python extract_frames.py
```

`requirements.txt` hanya berisi Pillow; `subprocess`, `argparse`, dan `csv` sudah tersedia di Python dan tidak diinstal dengan pip. Bila sumber data atau folder keluaran berada di lokasi lain:

```powershell
python extract_frames.py --dataset "D:\lokasi\dataset" --output "D:\lokasi\data"
```

**Satu eksekusi memproses seluruh folder `subject*`** secara berurutan. Setiap peserta memakai tepat satu video webcam `*1.avi` dan `gt.txt`; audio/wearcam `*2.avi` tidak diolah. Setiap peserta menghasilkan:

```text
data/
├── subject1/
│   ├── frames/
│   │   ├── frame_000000.jpg  # JPEG 1 FPS, warna, resolusi asli
│   │   └── ...
│   ├── manifest.csv         # satu baris per frame
│   └── preview.jpg          # cek visual beberapa timestamp
├── subject2/
│   ├── frames/
│   ├── manifest.csv
│   └── preview.jpg
└── ...
```

Struktur tersebut dibuat juga untuk peserta lain. CSV memuat `subject_id,video_name,frame_path,timestamp_sec,label`; `frame_path` relatif terhadap folder `data/`, misalnya `subject1/frames/frame_000000.jpg`. Baris bertimestamp `t` merujuk pada gambar `frame_{t:06d}.jpg`. `gt.txt` ditafsirkan sebagai interval `MMSS MMSS kode`, misalnya `0135` = 95 detik, dengan batas `[mulai, selesai)`; label `1` berarti masuk interval beranotasi, `0` berarti di luar. `0` **bukan** bukti tidak curang. Makna masing-masing kode perilaku belum dikonfirmasi. Buka pratinjau per peserta dan cocokkan interval dengan video sebelum memakai label.

Hasil yang sudah lengkap dan konsisten dilewati saat dijalankan ulang. Output peserta yang **parsial/tidak valid tidak ditimpa atau dihapus**; skrip melaporkan peserta itu sebagai gagal dan meneruskan peserta lain. Setelah memeriksa data parsial, pindahkan atau hapus **hanya** folder `data/<subject>/` milik peserta tersebut sebelum mencoba kembali. Proses keluar dengan kode gagal jika ada peserta yang gagal.

**Output struktur lama** (`data/frames/`, `data/manifests/`, `data/previews/`) tidak dimigrasikan, dihapus, atau digunakan ulang otomatis. Sebelum ekstraksi pertama dengan struktur baru, pindahkan folder `data/` lama sebagai cadangan agar hasil lama dan baru tidak tercampur. Skrip akan membuat struktur baru saat dijalankan.

Pemeriksaan logika konversi waktu dan batas interval (opsional):

```powershell
python -m unittest test_preprocessing.py
```

## Kaggle dan GitHub

Unggah `data/` sebagai **Kaggle Dataset privat** hanya jika izin dataset asal mengizinkannya; gunakan `frame_path` pada CSV relatif ke folder tersebut. `data/`, `dataset/`, dan arsip diabaikan Git sehingga tidak ikut GitHub. Jika kelak melatih model, bagi train/validation/test **berdasarkan peserta**, bukan membagi acak frame dari video yang sama. Dataset berisi peserta pemeranan dan peserta ujian nyata; hal ini perlu dicatat saat menafsirkan hasil.
