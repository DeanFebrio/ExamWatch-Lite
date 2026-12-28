# ExamWatch-Lite

**Mendeteksi indikasi kecurangan ujian online dari dua kamera dengan model yang ringan.**

Proyek mata kuliah Computer Vision. Sistem melihat gambar **webcam** (menghadap peserta) dan **wearcam** (kamera yang dikenakan peserta, mengikuti arah pandang), lalu menebak perilaku peserta pada detik itu. Hasilnya hanya tanda untuk ditinjau pengawas, bukan keputusan bahwa peserta berbuat curang.

Kami membandingkan dua model yang dilatih **dari nol, tanpa bobot pretrained**:

1. **CNN** rancangan sendiri.
2. **YOLO26n**, arsitektur deteksi objek yang sudah ada, tetapi bobotnya dimulai dari acak.

**Hasil singkat:** kedua model hampir sama baiknya dalam mengenali perilaku (accuracy test sekitar 75%). CNN lebih kecil dan lebih cepat di GPU, sedangkan YOLO26n jauh lebih baik dalam menemukan objek. Keduanya belum cukup akurat untuk dipakai tanpa pengawas.

## Daftar isi

1. [Cara kerja](#1-cara-kerja)
2. [Dataset](#2-dataset)
3. [Langkah yang dikerjakan](#3-langkah-yang-dikerjakan)
4. [Rancangan model](#4-rancangan-model)
5. [Hasil](#5-hasil)
6. [Perbandingan dengan pretrained dan tahap sebelumnya](#6-perbandingan-dengan-pretrained-dan-tahap-sebelumnya)
7. [Isi repositori](#7-isi-repositori)
8. [Cara menjalankan](#8-cara-menjalankan)
9. [Batasan](#9-batasan)

## 1. Cara kerja

```text
gambar webcam  --+
                 +--> model --+--> perilaku peserta (6 kelas)
gambar wearcam --+            +--> kotak objek (orang, buku, ponsel, layar)
```

Input model adalah satu gambar webcam dan satu gambar wearcam pada detik yang sama. Setiap model menghasilkan dua output:

| Output | Isi | Dilatih dan diuji dengan |
|---|---|---|
| Klasifikasi | Satu dari enam kelas perilaku | OEP (video ujian) |
| Bounding box | Lokasi orang, buku, ponsel, dan layar | COCO (foto umum) |

Bounding box memakai COCO karena dataset OEP tidak memiliki label kotak objek.

## 2. Dataset

### OEP (Online Exam Proctoring)

[Dataset OEP](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset) dari Michigan State University berisi rekaman 24 peserta: 15 aktor dan 9 peserta ujian nyata. Dataset ini berasal dari makalah [Automated Online Exam Proctoring](https://cvlab.cs.unc.edu/pdfs/Atoum_Chen_Liu_Hsu_Liu_OEP.pdf) (Atoum dkk.). Kami mengambil satu gambar per detik dari kedua kamera, sehingga terkumpul 25.136 pasang gambar.

Jumlah detik untuk setiap kelas:

| Kode | Kelas | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | Di luar anotasi (tidak ditandai mencontek) | 10.910 | 2.914 | 4.586 |
| 1 | Buku atau catatan | 737 | 68 | 316 |
| 2 | Percakapan | 1.424 | 803 | 1.123 |
| 3 | Internet | 931 | 292 | 166 |
| 5 | Ponsel atau perangkat lain | 81 | 0 | 25 |
| 6 | Belum terverifikasi | 296 | 71 | 61 |
| | **Total** | **14.379** | **4.148** | **6.277** |

- Kode 4 tidak ada di dataset, dan arti kode 6 tidak dijelaskan oleh sumbernya.
- Sebanyak 332 detik memiliki lebih dari satu kode. Detik ini tidak dipakai untuk enam kelas, tetapi tetap dihitung sebagai kejadian mencontek.
- Data dibagi **berdasarkan peserta**: 14 untuk train, 4 untuk validation, dan 6 untuk test. Jadi model diuji pada orang yang belum pernah dilihatnya.

Contoh video dua kamera (seluruhnya dari data train): [di luar anotasi](streamlit/assets/eda/class0_subject22_501-509.mp4), [buku/catatan](streamlit/assets/eda/class1_subject3_365-373.mp4), [percakapan](streamlit/assets/eda/class2_subject13_991-999.mp4), [internet](streamlit/assets/eda/class3_subject8_403-411.mp4), [ponsel](streamlit/assets/eda/class5_subject9_494-502.mp4), [kode 6](streamlit/assets/eda/class6_subject7_308-316.mp4).

### COCO 2017

Dari [COCO 2017](https://cocodataset.org/#download) kami mengambil 5.400 gambar train, 450 validation, dan 450 test yang berisi `person`, `book`, `cell phone`, atau `tv`, ditambah gambar tanpa keempat objek tersebut. Kategori `tv` mewakili layar.

## 3. Langkah yang dikerjakan

1. **Eksplorasi data (EDA).** Memeriksa jumlah kelas, durasi kejadian, kecerahan, dan kesesuaian waktu kedua kamera. Temuan utamanya: data sangat tidak seimbang, karena 73% detik adalah kelas 0 dan ponsel hanya 0,4%.
2. **Menyiapkan gambar.** Setiap gambar diubah menjadi 288 × 384 piksel.
3. **Training tahap COCO (50 epoch).** Model belajar mengenali objek, dimulai dari bobot acak.
4. **Training tahap OEP (paling lama 20 epoch).** Model belajar enam perilaku sambil tetap berlatih bounding box dari COCO. Tahap ini diulang dengan tiga *seed* (42, 43, 44) agar hasilnya tidak bergantung pada satu percobaan.
5. **Evaluasi pada data test.** Model dipilih hanya dari data validation. Data test tidak dipakai untuk memilih model.
6. **Kompresi.** Model diperkecil menjadi FP16 dan INT8, lalu diuji ulang.

Pengaturan training tahap OEP sama untuk kedua model:

| Pengaturan | Nilai |
|---|---|
| Optimizer | AdamW, learning rate 0,0003, turun mengikuti kurva cosine |
| Isi satu batch | 16 pasang gambar OEP dan 32 gambar COCO |
| Kelas tidak seimbang | Kelas yang jarang mendapat bobot loss lebih besar |
| Augmentasi | Zoom, geser, dan perubahan warna. Gambar COCO juga dibalik kiri-kanan |
| Early stopping | Berhenti jika 5 epoch tidak membaik |
| Bobot yang dinilai | Rata-rata bergerak bobot (EMA) |

Pada tahap COCO, CNN memakai fungsi training buatan sendiri, sedangkan YOLO26n memakai training bawaan Ultralytics.

## 4. Rancangan model

Kedua model memproses webcam dan wearcam dengan jaringan yang sama. Ringkasan fitur dari kedua kamera digabung, lalu masuk ke bagian klasifikasi yang bentuknya juga sama.

### CNN rancangan sendiri

```text
RGB + tepi Sobel (4 channel)
  --> 5 blok konvolusi: 32 -> 48 -> 96 -> 192 -> 256 channel
        +--> rata-rata fitur --> gabung 2 kamera --> 6 perilaku
        +--> gabung fitur 3 ukuran --> 36 x 48 sel --> objek + kotak
```

- Encoder memiliki 16 lapisan konvolusi tanpa *skip connection*.
- **Tepi Sobel** ditambahkan sebagai channel keempat untuk menonjolkan garis tepi objek.
- Blok dalam memakai ***depthwise separable convolution***: satu konvolusi dipecah menjadi dua langkah yang lebih ringan. Idenya terinspirasi dari MobileNet, tetapi arsitektur dan bobot MobileNet tidak dipakai.

### YOLO26n

- Arsitektur diambil dari `yolo26n.yaml`, tanpa memuat bobot apa pun.
- Fitur dari akhir backbone dipakai untuk klasifikasi enam perilaku.
- Bounding box memakai bagian deteksi bawaan YOLO26n.

"YOLO" adalah nama arsitektur, bukan berarti pretrained. Model menjadi pretrained hanya jika bobot yang sudah dilatih ikut dimuat.

## 5. Hasil

### Arti metrik

| Metrik | Arti | Lebih baik jika |
|---|---|---|
| Accuracy | Persentase detik yang ditebak benar | Tinggi |
| Macro F1 | Rata-rata nilai semua kelas, sehingga kelas yang jarang ikut dihitung sama penting | Tinggi |
| Event recall | Persentase kejadian mencontek yang tertangkap minimal satu detik | Tinggi |
| Mode peringatan | Peringatan muncul jika peluang mencontek melewati ambang. Ambang dipilih agar minimal 80% kejadian pada validation tertangkap | - |
| Alarm palsu | Menit peringatan yang salah dalam satu jam video, pada mode peringatan | Rendah |
| mAP@50 | Ketepatan bounding box pada foto COCO | Tinggi |

**Baseline** adalah model yang selalu menjawab kelas 0. Accuracy-nya sudah 73,06% pada data test, padahal tidak menangkap satu pun kejadian. Karena itu, accuracy tidak cukup dibaca sendirian.

### Hasil pada data test

Rata-rata tiga seed. Angka setelah ± adalah simpangan baku.

| | CNN | YOLO26n |
|---|---:|---:|
| Accuracy | 74,93% ± 1,96 | 74,43% ± 2,87 |
| Macro F1 | 0,4354 ± 0,0359 | 0,4280 ± 0,0467 |
| Event recall | 0,6233 | **0,6667** |
| Event recall, mode peringatan | **0,8076** | 0,7615 |
| Alarm palsu (menit per jam) | 13,50 | **10,50** |
| mAP@50 (COCO) | 0,2457 | **0,3675** |
| Jumlah parameter | **1.201.006** | 2.571.798 |
| Waktu per pasang gambar di GPU T4 | **8,2 ms** | 23,8 ms |

Untuk perbandingan, Macro F1 pada validation adalah 0,5449 (CNN) dan **0,5809** (YOLO26n).

- **Mengenali perilaku:** hampir sama. Selisih accuracy dan Macro F1 test lebih kecil daripada variasi antar-seed.
- **Menemukan objek:** YOLO26n jauh lebih baik.
- **Ukuran dan kecepatan:** CNN memiliki kurang dari setengah parameter YOLO26n dan sekitar tiga kali lebih cepat di GPU.

### Hasil per kelas

Nilai F1 pada data test, memakai gabungan ketiga seed (peluangnya dirata-rata):

| Kelas | CNN | YOLO26n |
|---|---:|---:|
| 0: Di luar anotasi | 0,859 | 0,852 |
| 1: Buku atau catatan | 0,383 | **0,479** |
| 2: Percakapan | 0,422 | **0,485** |
| 3: Internet | 0,469 | **0,521** |
| 5: Ponsel | 0 | 0 |
| 6: Belum terverifikasi | **0,613** | 0,038 |
| **Accuracy / Macro F1** | 75,61% / **0,4578** | 75,96% / 0,3959 |

YOLO26n lebih baik pada buku, percakapan, dan internet. Macro F1 gabungan CNN lebih tinggi terutama karena kode 6, yang artinya belum diketahui dan hanya muncul 61 detik. Ponsel belum pernah ditebak dengan benar oleh gabungan kedua model.

| CNN | YOLO26n |
|---|---|
| ![Confusion matrix CNN](<output/classification/Gabungan 3 seed_test_confusion.png>) | ![Confusion matrix YOLO26n](<output/detection/Gabungan 3 seed_test_confusion.png>) |

### Kompresi

Diuji pada satu model terpilih per metode (seed 43):

| Format | Ukuran CNN | Macro F1 CNN | Ukuran YOLO26n | Macro F1 YOLO26n |
|---|---:|---:|---:|---:|
| FP32 (asli) | 4,65 MiB | 0,4581 | 10,09 MiB | 0,4174 |
| FP16 | 2,35 MiB | 0,4582 | 5,16 MiB | 0,4168 |
| INT8 | 1,28 MiB | **0,3654** | 2,88 MiB | 0,4166 |

FP16 aman untuk keduanya. INT8 aman untuk YOLO26n, tetapi menurunkan kualitas CNN, jadi gunakan FP16 untuk CNN.

## 6. Perbandingan dengan pretrained dan tahap sebelumnya

Proyek ini dikerjakan dalam tujuh tahap. **Tahap 7 adalah hasil utama.** Tahap 6 memakai bobot awal ImageNet dan hanya menjadi pembanding, untuk melihat selisihnya dengan model pretrained.

| Tahap | Model CNN | Accuracy | Macro F1 | mAP@50 | Model YOLO | Accuracy | Macro F1 | mAP@50 |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1 | CNN klasifikasi saja | 72,61% | 0,3479 | - | YOLO11n + MLP | 65,40% | 0,1923 | 0,1820 |
| 2 | CNN tahap 1 yang dioptimasi | 72,96% | 0,3621 | - | YOLO11n + MLP | 65,29% | 0,3472 | 0,3170 |
| 3 | CNN dua output | 68,37% | 0,3547 | 0,0005 | YOLO26n + MLP | 64,26% | 0,3136 | 0,3410 |
| 4 | CNN dua output, COCO lalu OEP | 71,78% | 0,3949 | 0,2220 | YOLO26n + MLP | 61,30% | 0,2908 | 0,3684 |
| 5 | Uji attention, tidak terpilih | 71,98% | 0,3820 | 0,2163 | Uji attention, tidak terpilih | 62,03% | 0,2793 | 0,3684 |
| 6 | MobileNetV2 **pretrained** | 78,77% | 0,5143 | 0,3523 | YOLO26n **pretrained** | 79,14% | 0,5717 | 0,4634 |
| **7** | **CNN sendiri, bobot acak** | **74,93%** | **0,4354** | **0,2457** | **YOLO26n, bobot acak** | **74,43%** | **0,4280** | **0,3675** |

Semua angka berasal dari data test. Tahap 1 dan 2 memakai satu seed, sedangkan tahap 3 sampai 7 memakai rata-rata tiga seed. Data COCO dan cara menghitung mAP pada tahap 1 sampai 3 berbeda dari tahap 4 sampai 7, jadi mAP kedua kelompok tidak bisa dibandingkan langsung.

- **Bobot pretrained masih lebih baik.** Accuracy tahap 6 lebih tinggi sekitar 4 sampai 5 poin, dan Macro F1 serta mAP-nya juga lebih tinggi.
- Untuk YOLO26n, tahap 6 dan 7 hampir hanya berbeda pada bobot awal. Untuk CNN, arsitekturnya juga berbeda, sehingga selisihnya bukan hanya karena bobot awal.
- **CNN tahap 7 menggantikan CNN tahap 4** karena mAP@50 validation-nya lebih baik (0,2220 dan 0,2009), parameternya 40% lebih sedikit, dan Macro F1 validation-nya praktis sama (0,5449 dan 0,5473).

Sebelum tahap 1, kami juga mencoba klasifikasi dua kelas (mencontek atau tidak) hanya dari webcam. Demo Streamlit masih memakai model tersebut.

Notebook dan penjelasan rinci tahap 1 sampai 6 tersimpan di [riwayat Git, commit `65d1bfc1`](https://github.com/DeanFebrio/ExamWatch-Lite/tree/65d1bfc1).

## 7. Isi repositori

| File atau folder | Isi |
|---|---|
| [`examwatch_lite_eda.ipynb`](examwatch_lite_eda.ipynb) | Eksplorasi dataset OEP |
| [`examwatch_lite.ipynb`](examwatch_lite.ipynb) | Kode CNN, belum dijalankan |
| [`examwatch-lite-kaggle.ipynb`](examwatch-lite-kaggle.ipynb) | Kode CNN yang sama, sudah dijalankan di Kaggle beserta hasilnya |
| [`examwatch_lite_detection.ipynb`](examwatch_lite_detection.ipynb) | Kode YOLO26n, belum dijalankan |
| [`examwatch-lite-detection-kaggle.ipynb`](examwatch-lite-detection-kaggle.ipynb) | Kode YOLO26n yang sama, sudah dijalankan di Kaggle beserta hasilnya |
| [`output/classification/`](output/classification) | Bobot, grafik, dan tabel hasil CNN |
| [`output/detection/`](output/detection) | Bobot, grafik, dan tabel hasil YOLO26n |
| [`streamlit/`](streamlit/README.md) | Demo web dengan model dua kelas yang lama |

**Mulai dari mana?** Buka `examwatch-lite-kaggle.ipynb` untuk melihat proses CNN dari awal sampai hasil, lalu `examwatch-lite-detection-kaggle.ipynb` untuk YOLO26n.

File penting di dalam `output/`:

| File | Isi |
|---|---|
| `hasil_cnn.csv`, `hasil_yolo.csv` | Semua angka hasil, per seed dan per format model |
| `tahap2_seed42.pt`, `tahap2_seed43.pt`, `tahap2_seed44.pt` | Bobot akhir setiap seed |
| `fp32.pt`, `fp16.pt`, `fp32.onnx`, `int8.onnx` | Model terpilih dalam beberapa format |
| `*_history.csv`, `*_history.png` | Perkembangan training per epoch |
| `*_test_report.txt`, `*_test_confusion.png` | Hasil per kelas pada data test |

## 8. Cara menjalankan

### Training di Kaggle

1. Impor `examwatch_lite.ipynb` (CNN) atau `examwatch_lite_detection.ipynb` (YOLO26n) ke Kaggle.
2. Lewat **Add Input**, tambahkan `raajanwankhade/oep-dataset` dan `awsaf49/coco-2017-dataset`.
3. Aktifkan GPU dan internet, lalu pilih **Save Version > Save & Run All**.

Training YOLO26n memakan sekitar 3,5 jam dengan GPU T4. Kedua notebook tidak saling bergantung.

### EDA di laptop

Pasang FFmpeg, letakkan folder `subject1` sampai `subject24` di `dataset/`, lalu:

```bash
python -m pip install -r requirements.txt pandas
```

Buka `examwatch_lite_eda.ipynb` dari folder utama proyek dan jalankan semua sel.

### Demo Streamlit

```bash
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/demo_streamlit.py
```

### Memakai model CNN

`fp32.onnx` dan `int8.onnx` menerima input `images` bertipe `float32` berukuran `(batch, 2, 3, 288, 384)`: webcam lalu wearcam, warna RGB, nilai piksel dibagi 255. Output `classes` berisi skor untuk kode `[0, 1, 2, 3, 5, 6]`, dan `boxes` berisi tebakan objek per sel yang masih perlu diolah dengan fungsi `decode` di notebook.

## 9. Batasan

- **Belum bisa mengambil keputusan sendiri.** Mode peringatan masih menghasilkan sekitar 10 sampai 14 menit alarm palsu per jam.
- **Ponsel belum dikenali.** Contohnya hanya 81 detik pada train, tidak ada pada validation, dan 25 detik pada test.
- **Percakapan sulit dilihat dari satu gambar.** Audio dan gerakan antardetik belum dipakai.
- **Pesertanya sedikit.** Hanya 4 peserta validation dan 6 peserta test, sehingga hasil pada orang lain bisa berbeda. Data test juga sudah dilihat pada beberapa tahap, jadi hasil akhirnya perlu diuji pada peserta baru.
- **mAP@50 diukur pada foto COCO**, bukan ruang ujian, karena OEP tidak memiliki label kotak.
- **Kelas 0 berarti "tidak ditandai"**, bukan jaminan bahwa peserta tidak mencontek.
- **Kecepatan diukur di Kaggle**, belum di perangkat kecil.

Dataset memuat wajah peserta. Gunakan video, gambar, dan hasilnya sesuai izin dari sumber dataset.
