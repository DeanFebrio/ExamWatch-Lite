# ExamWatch-Lite

**Lightweight Perception and Decision-Making by Computer Vision**

ExamWatch-Lite merupakan proyek deteksi dan klasifikasi indikasi kecurangan ujian online menggunakan dua sudut pandang: webcam yang menghadap peserta dan wearcam yang merekam arah pandang peserta. Penelitian membandingkan klasifikasi perilaku langsung dengan pendekatan object detection yang dilanjutkan dengan klasifikasi perilaku.

Seluruh model utama dilatih dari bobot acak (*non-pretrained*). Eksperimen kompresi mengukur perubahan akurasi, F1-score, ukuran model dan latensi untuk menilai kelayakan deployment pada perangkat dengan sumber daya terbatas. Prediksi digunakan sebagai indikasi perilaku untuk ditinjau manusia.

## 1. Struktur penelitian

| Notebook | Isi |
|---|---|
| [`examwatch_lite_eda.ipynb`](examwatch_lite_eda.ipynb) | Eksplorasi dataset OEP, distribusi enam kelas, durasi, sinkronisasi kamera, kecerahan, perubahan intensitas, dan contoh media. |
| [`examwatch_lite.ipynb`](examwatch_lite.ipynb) | Empat model dual-view classification, ablation fitur, evaluasi dan kompresi. |
| [`examwatch_lite_detection.ipynb`](examwatch_lite_detection.ipynb) | YOLO11n dan FCOS dari nol, bounding box, klasifikasi perilaku berbasis fitur objek, evaluasi dan kompresi. |

EDA telah dijalankan. Hasil eksperimen classification pertama tersedia secara lokal; notebook detection masih dalam tahap pengujian setelah perbaikan stabilitas FCOS. Perbandingan akhir kedua pendekatan akan disusun secara terpisah menggunakan hasil evaluasi pada data OEP yang sama.

## 2. Dataset

### MSU Online Exam Proctoring (OEP)

Sumber: [MSU OEP Dataset di Kaggle](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset) dan [Automated Online Exam Proctoring](https://cvlab.cs.unc.edu/pdfs/Atoum_Chen_Liu_Hsu_Liu_OEP.pdf), Yousef Atoum, Liping Chen, Alex X. Liu, Stephen D. H. Hsu, dan Xiaoming Liu, IEEE Transactions on Multimedia.

Dataset berisi 24 peserta, terdiri dari 15 aktor dan 9 peserta ujian nyata. Setiap peserta memiliki video webcam (`*1.avi`), wearcam (`*2.avi`), audio WAV, dan ground truth `gt.txt`. Penelitian saat ini menggunakan kedua video serta anotasi waktu.

| Karakteristik | Hasil EDA |
|---|---:|
| Peserta | 24 |
| Video webcam / wearcam | 24 / 24 |
| Resolusi dan FPS asli | 640 × 480, 25 FPS |
| Durasi setiap kamera (total) | 25.139,04 detik |
| Gambar hasil ekstraksi 1 FPS | 50.272 |
| Pasangan frame | 25.136 |
| Baris anotasi | 565 |
| Pasangan dengan overlap antarkelas | 332 |
| Pasangan dengan label eksklusif | 24.804 |

Setiap baris `gt.txt` berisi waktu mulai, waktu selesai, dan kode perilaku. Contoh `0135 0204 1` berarti kode 1 aktif pada interval [01:35, 02:04), dengan batas akhir tidak termasuk.

### Kelas perilaku

| Kode OEP | Indeks model | Kelas | Train | Validation | Test | Total eksklusif |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 0 | Di luar anotasi | 10.910 | 2.914 | 4.586 | 18.410 |
| 1 | 1 | Buku atau catatan | 737 | 68 | 316 | 1.121 |
| 2 | 2 | Percakapan | 1.424 | 803 | 1.123 | 3.350 |
| 3 | 3 | Internet | 931 | 292 | 166 | 1.389 |
| 5 | 4 | Ponsel atau perangkat lain | 81 | 0 | 25 | 106 |
| 6 | 5 | Belum terverifikasi | 296 | 71 | 61 | 428 |
| | | **Total** | **14.379** | **4.148** | **6.277** | **24.804** |

Kode 4 tidak ditemukan pada dataset lokal. Arti kode 6 belum terverifikasi dari paper. Timestamp dengan beberapa kode aktif disimpan dalam manifest; 332 pasangan tersebut tidak menjadi target multiclass eksklusif, tetapi tetap digunakan sebagai konteks temporal dan dalam evaluasi biner.

### Pembagian data OEP

Split dilakukan berdasarkan peserta dengan seed 42, sehingga kedua kamera dari seorang peserta selalu berada pada bagian data yang sama.

| Split | Subject ID | Aktor | Ujian nyata | Pasangan 1 FPS |
|---|---|---:|---:|---:|
| Train | 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 22, 23, 24 | 9 | 5 | 14.493 |
| Validation | 4, 5, 11, 18 | 2 | 2 | 4.298 |
| Test | 1, 2, 10, 19, 20, 21 | 4 | 2 | 6.345 |
| **Total** | **24 peserta** | **15** | **9** | **25.136** |

Kelas ponsel (kode 5) tidak tersedia pada validation dan hanya berasal dari empat peserta. Macro F1 validation untuk pemilihan model dihitung berdasarkan kelas yang memiliki support; test mencakup enam kelas. Pembagian ini dipertahankan untuk konsistensi eksperimen, termasuk peserta test yang pernah dipakai dalam eksperimen terdahulu.

### COCO 2017

[COCO 2017](https://cocodataset.org/#download) menyediakan ground truth bounding box untuk melatih detector. Empat kategori yang dipakai adalah `person`, `book`, `cell phone`, dan `tv`. Kategori `tv` digunakan sebagai indikator objek layar, tetapi tidak membuktikan keberadaan monitor komputer atau penggunaan internet.

Notebook detection mengambil subset deterministik dari `train2017` untuk train dan validation, serta `val2017` untuk test. Kuota maksimalnya adalah 2.700 gambar training dan masing-masing 450 gambar validation/test, termasuk gambar tanpa objek target. Semua anotasi empat kategori pada gambar terpilih dipertahankan, kecuali gambar dengan crowd target atau kotak tidak valid.

## 3. Metode penelitian

### Preprocessing dan EDA

FFmpeg mengekstrak kedua kamera pada 1 FPS (`fps=1:start_time=0,scale=320:-2`, JPEG quality 3). Pasangan webcam dan wearcam dibentuk berdasarkan peserta dan timestamp. Manifest menyimpan kode anotasi asli, indeks kelas dan label biner.

EDA menunjukkan distribusi kelas yang tidak seimbang dan tumpang tindih kecerahan antara interval beranotasi dan di luar anotasi. Analisis perubahan intensitas, durasi kejadian, dan contoh visual dari kedua kamera menjadi dasar pengujian fitur spasial dan temporal.

### A. Dual-view classification

Setiap kamera menggunakan gambar berukuran 192 × 144 dengan lima channel: RGB, Sobel magnitude dan frame difference. Sobel mengekstrak tepi, sedangkan frame difference menjaga informasi lokasi perubahan intensitas dari detik sebelumnya. Rotasi kecil diterapkan bersama pada channel dan urutan frame selama training.

```text
Webcam + Wearcam → RGB, Sobel, Motion → Shared CNN encoder
                 → Feature fusion → Classifier → 6 kelas perilaku
```

| Model | Arsitektur |
|---|---|
| Standard Dual-View CNN | Konvolusi standar dan pooling, sebagai baseline. |
| ExamWatch Lightweight CNN | Depthwise-separable convolution, inverted residual dan squeeze-excitation. |
| ExamWatch Temporal CNN | Encoder ExamWatch dan temporal Conv1D untuk tiga detik terakhir. |
| ResNet18 Dual-View | Residual blocks [2, 2, 2, 2], dengan stem lima channel. |

Training menggunakan AdamW, weighted CrossEntropyLoss, maksimal 50 epoch, patience 15, batch size 16 dan best checkpoint berdasarkan validation Macro F1. Ablation membandingkan RGB, RGB + Sobel, dan RGB + Sobel + Motion pada ExamWatch CNN.

### B. Object detection dan klasifikasi perilaku

```text
COCO 2017 → Training object detector dari nol
                         ↓
Webcam + Wearcam → Bounding box, label objek, confidence
                 → Fitur objek spasial-temporal → MLP → 6 kelas perilaku
```

| Model | Arsitektur | Presisi training | Learning rate awal |
|---|---|---|---:|
| YOLO11n | One-stage detector dari konfigurasi YAML | AMP dengan retry FP32 | 0,001 |
| FCOS | Anchor-free detector dengan ResNet18-FPN | FP32 | 0,0003 |

Detector menerima gambar RGB 320 × 240 dan menghasilkan koordinat bounding box `xyxy`, label objek serta confidence. Gambar COCO di-letterbox ke ukuran input dan koordinat anotasi disesuaikan.

Untuk setiap kategori objek dan kamera, pipeline mengekstrak jumlah deteksi, confidence maksimum, luas kotak relatif, titik pusat (x, y), gerakan regional dan perubahan titik pusat. Fitur empat kategori dari dua kamera dan tiga detik terakhir menghasilkan 168 nilai masukan MLP. MLP belajar dari label perilaku OEP, menggunakan weighted CrossEntropyLoss dan normalisasi berdasarkan train.

Detector dilatih maksimal 50 epoch dengan patience 15, batch size 8 dan checkpoint terbaik berdasarkan validation mAP@50:95. MLP memilih checkpoint berdasarkan validation Macro F1. FCOS memakai gradient clipping dan pemulihan epoch dengan learning rate yang lebih rendah apabila training tidak stabil secara numerik. Jika pemulihan gagal setelah terdapat epoch yang valid, status penghentian dicatat dan checkpoint terbaik tetap dievaluasi.

### Kompresi model

| Teknik | Classification | Detection |
|---|---|---|
| FP16 | Ekspor TorchScript FP16 untuk inferensi GPU | Penyimpanan bobot FP16, dimuat kembali ke FP32 |
| INT8 | Static post-training quantization ONNX, kalibrasi dari train | Penyimpanan bobot INT8 dengan skala per tensor, dekuantisasi saat inferensi |
| Channel reduction + knowledge distillation | Student dengan lebar channel 50% | Tidak termasuk dalam eksperimen saat ini |

Seluruh evaluasi compression menggunakan validation dan test. Pada detection, ukuran file mencakup detector, MLP, parameter normalisasi serta metadata. Latency pipeline mencakup deteksi, postprocessing, ekstraksi fitur dan MLP. Pengujian INT8 penyimpanan pada detector tidak mengukur kecepatan kernel INT8.

## 4. Evaluasi performa

| Aspek | Metrik |
|---|---|
| Klasifikasi enam kelas OEP | Accuracy, macro precision, macro recall, Macro F1, Weighted F1, classification report, confusion matrix |
| Deteksi indikasi perilaku | Binary F1, event recall, menit positif palsu per jam video |
| Object detection pada subset COCO | mAP@50, mAP@50:95, precision, recall, mean matched IoU |
| Efisiensi | Jumlah parameter, MACs Conv/Linear, ukuran artefak dan latensi |
| Kompresi | Accuracy, F1, ukuran, dan latensi sebelum/sesudah; khusus detector juga mAP |

### Hasil classification pertama

Hasil aktual dari `kaggle results/classification_1/examwatch-output/output/evaluation/model_comparison.csv`. Metrik multiclass dihitung pada 4.148 sampel validation dan 6.277 sampel test. Semua model menggunakan RGB + Sobel + Motion.

| Model | Accuracy validation | Macro F1 validation | Accuracy test | Macro F1 test | Parameter | MACs (juta) | Ukuran FP32 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard CNN | 73,02% | 0,4290 | 72,61% | 0,3479 | 455.910 | 211,08 | 1,80 |
| ExamWatch CNN | 70,13% | 0,4221 | 64,81% | 0,3189 | 402.358 | 47,11 | 1,84 |
| Temporal CNN | 69,14% | 0,4407 | 58,16% | 0,2818 | 467.894 | 141,34 | 2,09 |
| ResNet18 | 67,50% | 0,4137 | 64,33% | 0,3439 | 11.314.758 | 2.135,79 | 43,38 |

Temporal CNN memperoleh Macro F1 validation tertinggi pada run ini, tetapi performanya turun pada test. Standard CNN memiliki accuracy test tertinggi di antara empat model asli, sedangkan ExamWatch memiliki kebutuhan MAC paling rendah. Baseline selalu memprediksi kelas 0 memperoleh accuracy test 73,06%, sehingga accuracy perlu dibaca bersama Macro F1 dan event recall.

### Contoh hasil kompresi classification

Berikut hasil ExamWatch CNN pada test dari `compression_comparison.csv` dalam direktori evaluasi run yang sama.

| Varian | Accuracy sebelum (%) | Accuracy sesudah (%) | Ukuran sebelum (MiB) | Ukuran sesudah (MiB) | Latency sebelum (ms) | Latency sesudah (ms) |
|---|---:|---:|---:|---:|---:|---:|
| FP16 (GPU) | 64,81 | 64,82 | 1,841 | 1,049 | 1,796 | 2,119 |
| INT8 (ONNX CPU) | 64,81 | 64,52 | 1,544 | 0,562 | 1,088 | 2,793 |
| Compact student (GPU) | 64,81 | 68,54 | 1,841 | 0,705 | 1,796 | 1,810 |

FP32 acuan mengikuti format dan runtime masing-masing varian. Latency classification mengukur inferensi model batch 1 pada host Kaggle. Compact student mengurangi parameter ExamWatch menjadi 106.998 dan MACs menjadi 16,35 juta. Model yang lebih kecil tidak selalu lebih cepat pada perangkat yang digunakan.

### Status object detection

Notebook detection menyediakan evaluasi COCO dan OEP, classification report lengkap, gambar bounding box berlabel confidence, serta tabel perbandingan sebelum/sesudah kompresi. Hasil lengkap YOLO11n dan FCOS setelah perbaikan terbaru belum tersedia untuk dicantumkan di sini. Karena OEP tidak memiliki anotasi bounding box, mAP COCO tidak boleh dianggap sebagai mAP pada video OEP.

## 5. Cara menjalankan

### EDA lokal

Siapkan FFmpeg dan FFprobe di PATH serta library notebook:

```bash
python -m pip install -r requirements.txt
python -m pip install pandas
```

Letakkan 24 folder `subject1` sampai `subject24` di `dataset/`. Buka `examwatch_lite_eda.ipynb` dari root proyek dan jalankan seluruh sel. Output ekstraksi menggunakan `output/dual_view_eda/`.

### Training di Kaggle

1. Impor `examwatch_lite.ipynb` untuk classification atau `examwatch_lite_detection.ipynb` untuk detection.
2. Tambahkan `raajanwankhade/oep-dataset` melalui **Add Input**.
3. Aktifkan GPU Accelerator dan internet untuk dependency. Notebook detection mencari COCO yang terpasang atau mengunduh anotasi resmi serta gambar subset yang diperlukan secara otomatis.
4. Pilih **Save Version > Save & Run All**. Training, validation, testing, penyimpanan dan kompresi dipanggil berurutan tanpa sakelar penonaktifan tahap.

Kedua notebook training dapat dijalankan secara terpisah. Detection tidak membutuhkan output classification maupun anotasi manual CVAT. Jika output detection dari run sebelumnya tersedia sebagai input, YOLO yang sudah selesai dapat digunakan kembali setelah pemeriksaan kompatibilitas data dan checkpoint; evaluasi dijalankan ulang.

### Struktur output

Classification (`/kaggle/working/output/`):

```text
output/
├── frames/subject1/webcam/
├── frames/subject1/wearcam/
├── features/
├── data/
├── models/
├── compression/
└── evaluation/
    ├── model_comparison.csv
    ├── ablation.csv
    └── compression_comparison.csv
```

Detection (`/kaggle/working/detection_output/`):

```text
detection_output/
├── coco/
├── frames/subject1/webcam/
├── frames/subject1/wearcam/
├── manifest.csv
├── coco_split.csv
├── yolo11n/
│   ├── fp32/
│   ├── fp16_storage/
│   └── int8_storage/
├── fcos/
│   ├── fp32/
│   ├── fp16_storage/
│   └── int8_storage/
├── detector_comparison.csv
├── detection_compression.csv
└── compression_before_after.csv
```

Setiap pipeline detection menyimpan metrik validation/test, prediksi perilaku, hasil deteksi objek, contoh bounding box, dan artefak model. `oep_detections.jsonl` berisi koordinat, label dan confidence objek pada kedua kamera. `pipeline.pt` menyimpan detector serta MLP; `compressed.pt` menyimpan versi terkompresi.

## 6. Eksperimen terdahulu dan batasan

Eksperimen biner webcam-only versi 1 sampai 6 tetap terdokumentasi di [archive/results](archive/results/README.md). Notebook `examwatch-lite-kaggle.ipynb`, `review_video.py` dan demo [Streamlit](streamlit/README.md) berasal dari pipeline biner terdahulu. Model dan protokol tersebut berbeda dari eksperimen dual-view enam kelas saat ini.

Kategori objek COCO hanya memberikan sebagian informasi yang diperlukan untuk mengenali perilaku OEP. Percakapan dan penggunaan internet tidak selalu dapat dibedakan dari gambar. Pengujian deployment pada perangkat embedded fisik belum dilakukan; hasil latency saat ini berasal dari host Kaggle. Simpan dataset, frame wajah peserta dan hasil eksperimen sensitif secara privat sesuai izin sumber data.
