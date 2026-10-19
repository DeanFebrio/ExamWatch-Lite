# ExamWatch-Lite — persiapan data dan model

Proyek mengubah video webcam [MSU Online Exam Proctoring Dataset](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset) menjadi gambar dan label, serta menyediakan kode training MobileNetV3-Small. **Training, inference, dan pengujian model belum dijalankan. Belum ada bobot hasil training atau hasil evaluasi.** Jangan unggah video/gambar peserta ujian ke GitHub.

## Model: Kaggle lebih dahulu, lokal kemudian

- `notebook/examwatch_kaggle.ipynb`: notebook mandiri untuk Kaggle; seluruh kode training tersedia langsung di sel notebook.
- `python/train.py`: kode training lokal dengan arsitektur dan alur training yang setara.
- `python/extract_frames.py`: ekstraksi frame dan label dari video OEP.
- `python/test_preprocessing.py` dan `python/test_training.py`: pemeriksaan logika untuk dijalankan nanti.
- `requirements.txt`: seluruh dependensi preprocessing dan training dalam satu berkas.

```text
ExamWatch-Lite/
├── python/
│   ├── extract_frames.py
│   ├── train.py
│   ├── test_preprocessing.py
│   └── test_training.py
├── notebook/
│   └── examwatch_kaggle.ipynb
├── data/
├── dataset/
├── requirements.txt
└── README.md
```

Perintah lokal di bawah dijalankan dari folder utama proyek. Lokasi relatif `data/`, `dataset/`, dan `runs/` dihitung dari folder tersebut. Notebook Kaggle dapat langsung diunggah; tidak ada langkah konversi dari `.py`.

Model memakai RGB 224 × 224 dengan padding agar rasio gambar terjaga, normalisasi ImageNet, dan augmentasi pencahayaan ringan pada training saja. MobileNetV3-Small pralatih diberi satu keluaran logit. Kepala klasifikasi dilatih selama 3 epoch, lalu backbone ikut dilatih maksimal 15 epoch dengan learning rate lebih kecil. Weighted BCE menghitung bobot kelas hanya dari training. Early stopping memakai patience 4 pada tahap fine-tuning; checkpoint dipilih dari F1 positif validation, dengan validation loss sebagai pemecah seri. Ambang prediksi juga dipilih hanya dari validation. Sigmoid model belum merupakan probabilitas kecurangan yang terkalibrasi.

Pembagian tetap berdasarkan peserta dan seed 42: **14 train (9 pemeranan + 5 ujian nyata), 4 validation (2 + 2), 6 test (4 + 2)**. Pembagian ini mengelompokkan jenis peserta, bukan stratifikasi seluruh kode perilaku. Semua 24 peserta harus tersedia dan setiap bagian harus memuat kedua label. Test dievaluasi setelah checkpoint dan ambang ditetapkan. Frame tunggal 1 FPS belum memodelkan urutan gerakan. Makna kode perilaku dan keterlihatannya pada webcam tetap perlu diaudit sebelum mengklaim deteksi kecurangan secara umum.

### Menjalankan nanti di Kaggle

1. Unggah `notebook/examwatch_kaggle.ipynb` ke Kaggle Notebook dan aktifkan GPU.
2. Tambahkan dataset hasil ekstraksi yang memuat `subject*/manifest.csv` beserta `subject*/frames/*.jpg`. Dataset AVI asli saja belum cukup. Patuhi izin dataset asal saat menyiapkan input Kaggle.
3. Ubah `CONFIG["data_dir"]` pada sel konfigurasi agar menunjuk ke folder induk `subject1`, ..., `subject24`, misalnya `/kaggle/input/examwatch-frames/data` atau `/kaggle/input/examwatch-frames`, sesuai susunan yang diunggah.
4. Untuk bobot ImageNet, aktifkan Internet saat bobot belum tersedia di cache. Alternatif tanpa Internet: tambahkan **state_dict torchvision MobileNetV3-Small resmi dengan kepala ImageNet 1000 kelas** sebagai input lalu isi `weights_path`. Jangan isi dengan `best.pt` proyek ini.
5. Jalankan sel notebook secara berurutan. Tidak ada instalasi pustaka otomatis; lingkungan harus menyediakan dependensi pada `requirements.txt`.

Sel `train(CONFIG)` baru menjalankan training saat dieksekusi. Hasil tersimpan di `/kaggle/working/examwatch-run`. Output baru harus kosong. Jika folder berisi hasil percobaan lain, pilih nama output baru; program tidak menghapusnya.

### Menjalankan nanti di lokal

**Perintah berikut disediakan untuk nanti; belum dijalankan pada laptop ini.**

```powershell
python -m pip install -r requirements.txt
python python/train.py --data-dir data --output-dir runs/mobilenet_v3_small --workers 0
```

GPU dipakai bila tersedia, selain itu CPU. Windows memakai `workers=0` secara default. Pengaturan notebook dan CLI yang setara menjalankan fungsi training yang sama; perbedaan perangkat/versi pustaka dapat menghasilkan angka yang berbeda.

Untuk melanjutkan dari checkpoint terakhir dengan pengaturan yang sama:

```powershell
python python/train.py --data-dir data --output-dir runs/mobilenet_v3_small --resume-from runs/mobilenet_v3_small/last.pt --workers 0
```

Gunakan **last.pt**, bukan best.pt. Checkpoint mencakup model, optimizer, AMP scaler, riwayat, state RNG PyTorch, dan model terbaik. Saat memindahkan checkpoint Kaggle ke lingkungan lain, samakan pengaturan training termasuk `workers`; perubahan perangkat tidak menjamin kelanjutan identik bit per bit. Output kosong baru juga dapat menerima checkpoint dari lokasi lain. Sidik manifest dan pembagian peserta diperiksa saat resume; gambar diasumsikan berasal dari versi dataset yang sama.

Hasil yang disimpan:

- `best.pt`, `last.pt`, `config.json`, `splits.json`, dan `data_summary.csv`.
- `history.csv` serta `learning_curves.png`.
- Metrik validation/test: accuracy, precision, recall, F1 positif, macro-F1, average precision, PR-AUC trapezoid, confusion matrix, dan hasil per peserta.
- CSV prediksi beserta subject, path, timestamp, label, skor, dan prediksi; CSV kesalahan bila ada; gambar confusion matrix.

Tidak ada hasil metrik yang diisi sebelum training. Kuantisasi, ONNX, deployment, dan analisis temporal belum termasuk tahap ini.

Versi Python dan notebook dapat diedit langsung pada folder masing-masing. Saat mengubah model atau alur training, sesuaikan kedua versi agar tetap setara.

Pemeriksaan logika tambahan tersedia untuk lingkungan training yang sudah siap, **belum dijalankan**:

```powershell
python python/test_training.py
```

Pemeriksaan tersebut mencakup pemisahan peserta, ambang dengan skor yang sama, dan penolakan path manifest di luar input. Tidak mengunduh bobot atau melakukan training.

## Menjalankan di PowerShell

Pastikan struktur `dataset/subject1/gt.txt`, `dataset/subject1/*1.avi`, ..., `dataset/subject24/gt.txt`, `dataset/subject24/*1.avi` sudah tersedia. Sediakan Python 3, serta aplikasi **FFmpeg dan FFprobe** di PATH (`ffmpeg -version` dan `ffprobe -version`). Aktifkan `.venv` bila sudah ada; lalu dari folder proyek:

```powershell
python -m pip install -r requirements.txt
python python/extract_frames.py
```

`requirements.txt` mencakup Pillow, PyTorch, torchvision, NumPy, scikit-learn, dan Matplotlib. Ekstraksi frame hanya memerlukan Pillow serta FFmpeg/FFprobe; `subprocess`, `argparse`, dan `csv` merupakan bagian dari Python. Bila sumber data atau folder keluaran berada di lokasi lain:

```powershell
python python/extract_frames.py --dataset "D:\lokasi\dataset" --output "D:\lokasi\data"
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
python python/test_preprocessing.py
```

## Kaggle dan GitHub

Unggah `data/` sebagai **Kaggle Dataset privat** hanya jika izin dataset asal mengizinkannya; gunakan `frame_path` pada CSV relatif ke folder tersebut. `data/`, `dataset/`, dan arsip diabaikan Git sehingga tidak ikut GitHub. Jika kelak melatih model, bagi train/validation/test **berdasarkan peserta**, bukan membagi acak frame dari video yang sama. Dataset berisi peserta pemeranan dan peserta ujian nyata; hal ini perlu dicatat saat menafsirkan hasil.
