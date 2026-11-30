# ExamWatch-Lite

## 1. Introduction

ExamWatch-Lite menguji apakah CNN ringan dapat membedakan frame webcam yang berada di dalam dan di luar interval perilaku beranotasi pada **MSU Online Exam Proctoring (OEP)**. Skor model dipakai untuk menandai frame yang perlu ditinjau. Satu frame tidak memberikan konteks yang cukup untuk menetapkan bahwa peserta curang.

## 2. About the Dataset

**Sumber:** [MSU Online Exam Proctoring Dataset, Kaggle](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset), oleh Yousef Atoum, Liping Chen, Alex X. Liu, Stephen D. H. Hsu, dan Xiaoming Liu. Dataset mencakup 24 peserta: 15 peserta memerankan perilaku kecurangan, sedangkan 9 mengerjakan ujian nyata dengan beberapa perilaku dipicu oleh pengawas.

- Setiap `subject*/` memuat video webcam `*1.avi` dan anotasi `gt.txt`. Audio dan video wearcam tidak digunakan.
- Anotasi berisi waktu mulai, waktu selesai, dan kode perilaku. Eksperimen ini menggabungkan semua kode: label `1` berarti timestamp masuk interval `[mulai, selesai)`, dan label `0` berarti timestamp berada di luar anotasi. Sebagian perilaku mungkin tidak terlihat dari webcam.
- Manifest lokal yang diperiksa berisi **25.136 frame**: 6.726 berlabel `1` dan 18.410 berlabel `0`. Jumlah ini adalah statistik data, bukan hasil training.
- Pembagian berdasarkan peserta, dengan seed 42: **14 train**, **4 validation**, dan **6 test**. Proporsi peserta pemeranan dan ujian nyata dipertimbangkan saat membagi data. Frame dari peserta yang sama tidak melintasi split.

## 3. Methods

1. **Preprocessing.** FFmpeg mengekstrak satu frame RGB per detik. Setiap frame dicatat di manifest bersama timestamp dan label. Model menerima gambar 192 × 192 dengan padding persegi yang menjaga rasio aspek. Mean/std ImageNet digunakan sebagai konstanta normalisasi input.
2. **Model non-pretrained.** `examwatch_cnn` adalah CNN buatan proyek dengan blok inverted residual dan depthwise-separable convolution. Model menghasilkan satu logit dan dilatih dari inisialisasi acak, tanpa bobot ImageNet atau model pralatih lain. Pada input 192 × 192, arsitektur memiliki 545.405 parameter dan sekitar 42,7 juta MAC untuk lapisan konvolusi dan linear.
3. **Training.** Baseline memakai AdamW, weighted BCE dengan bobot dari split train, augmentasi hanya pada train, serta warmup dan cosine decay. Konfigurasi awal: batch 64, learning rate 0,002, maksimal 50 epoch, dan early stopping dengan patience 10 setelah warmup. GPU CUDA menggunakan mixed precision.
4. **Evaluasi.** Checkpoint dan threshold dipilih berdasarkan F1 kelas positif pada validation. Test dievaluasi setelah keduanya ditetapkan. Skor sigmoid belum dikalibrasi sebagai probabilitas kecurangan.

## 4. Performance Analysis

**Training dan evaluasi pada dataset OEP belum dijalankan.** Precision, recall, F1, PR-AUC, confusion matrix, dan hasil per peserta akan diisi setelah baseline selesai. Analisis akan meninjau false positive, false negative, dan variasi hasil antar peserta. Ukuran checkpoint, latensi inferensi, dan dampak kompresi untuk deployment embedded belum diukur.

### Artefak hasil eksperimen

- [`results/`](results/) untuk laporan, konfigurasi, metrik agregat, riwayat training, dan grafik eksperimen terpilih. Cantumkan tautan Save Version Kaggle pada laporan atau README saat tersedia.
- [`models/`](models/) untuk `best.pt` terpilih beserta informasi pemakaiannya.
- Simpan `last.pt`, ZIP lengkap, dan prediksi per frame di Output Kaggle atau penyimpanan privat. Jangan commit video, frame, manifest asli, atau output sel notebook berisi gambar peserta. Kaggle mencantumkan lisensi dataset sebagai *Unknown*; periksa izin sumber sebelum membagikan data turunan atau bobot.

## 5. Coding

### Training di Kaggle

1. Impor [`kaggle/examwath_lite_1.ipynb`](kaggle/examwath_lite_1.ipynb) sebagai notebook dan pilih **GPU** pada pengaturan accelerator.
2. Pilih **Add Input** dan tambahkan dataset `raajanwankhade/oep-dataset`. `RAW_ROOT` harus menunjuk ke folder `OEP database` yang berisi `subject1` sampai `subject24`; sesuaikan jika lokasi mount berbeda. Ekstraksi memerlukan FFmpeg dan FFprobe pada PATH. Jika tidak tersedia dan Internet diizinkan, jalankan `!apt-get update` lalu `!apt-get install -y ffmpeg` dalam sel sementara. Alternatifnya, arahkan `FRAMES_INPUT` ke input yang sudah memuat `subject*/manifest.csv` dan `subject*/frames/`.
3. Jalankan sel dari awal sampai sebelum `train(CONFIG, ...)` untuk memeriksa GPU, input, ekstraksi, dan distribusi label. Jalankan tahap training dan evaluasi atau pilih **Save Version → Save & Run All** untuk menyimpan eksekusi lengkap. Hasil ditulis ke `/kaggle/working/examwath_lite_1/`.
4. Unduh `examwatch_results.zip` dari panel Output. Salin berkas untuk dosen mengikuti petunjuk di [`results/`](results/) dan [`models/`](models/). Jika mengunduh notebook hasil eksekusi untuk GitHub, biarkan `PREVIEW_SUBJECT = None` agar gambar peserta tidak tersimpan di sel.

Gunakan folder output baru untuk percobaan baru. Untuk melanjutkan training, lampirkan `last.pt` sebagai input, isi `resume_from`, dan pertahankan konfigurasi training serta manifest yang sama. Simpan `last.pt` terpisah karena tidak masuk ZIP hasil. Buat `examwath_lite_2.ipynb`, `examwath_lite_3.ipynb`, dan seterusnya saat ada eksperimen baru yang ingin dibandingkan.

### Eksperimen lokal

Instal dependensi dengan `python -m pip install -r requirements.txt`, sediakan FFmpeg dan FFprobe pada PATH, lalu buka notebook dari root repo dengan kernel Python tersebut. Ekstrak dataset hingga `dataset/subject1/gt.txt`, `dataset/subject2/gt.txt`, dan seterusnya.

| Notebook | Input dan keluaran |
|---|---|
| [`01_read_data.ipynb`](01_read_data.ipynb) | Membaca `dataset/` dan menampilkan durasi webcam serta statistik kode anotasi. |
| [`02_preprocessing.ipynb`](02_preprocessing.ipynb) | Membaca `dataset/`, membuat JPEG, `manifest.csv`, dan `preview.jpg` per peserta di `data/`, lalu menampilkan distribusi label. Output peserta lengkap digunakan ulang; jika parsial, periksa dan pindahkan folder peserta itu sebelum mengulang. |
| [`03_training.ipynb`](03_training.ipynb) | Membaca `data/` dan menulis checkpoint, konfigurasi, split, dan riwayat ke `local_outputs/examwath_lite_1/`. |
| [`04_evaluation.ipynb`](04_evaluation.ipynb) | Membaca checkpoint terbaik dan data yang sama dari disk. Menjalankan evaluasi tanpa melatih ulang, lalu menyimpan laporan dan grafik ke folder output yang sama. |

Folder `dataset/`, `data/`, dan `local_outputs/` diabaikan Git. Untuk pemeriksaan pipeline CPU dengan data sintetis, jalankan `python -m unittest discover -s tests`.
