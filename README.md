# ExamWatch-Lite

**Lightweight Perception and Decision-Making by Computer Vision**

ExamWatch-Lite merupakan proyek deteksi dan klasifikasi indikasi kecurangan ujian online menggunakan dua sudut pandang: webcam yang menghadap peserta dan wearcam yang merekam arah pandang peserta. Penelitian membandingkan klasifikasi perilaku langsung dengan pendekatan object detection yang dilanjutkan dengan klasifikasi perilaku.

Arsitektur utama dual-view pada tahap 1 sampai 5 dilatih dari bobot acak (*non-pretrained*). Tahap 6 memakai bobot awal ImageNet pada kedua metode. Eksperimen kompresi mengukur perubahan akurasi, F1-score, ukuran model dan latensi untuk menilai kelayakan deployment pada perangkat dengan sumber daya terbatas. Prediksi digunakan sebagai indikasi perilaku untuk ditinjau manusia.

## Hasil terbaru (tahap 6)

Tahap 6 memakai bobot awal ImageNet pada kedua metode: MobileNetV2 untuk CNN dan backbone `yolo26n-cls.pt` untuk YOLO26n. Input (288 × 384), bagian klasifikasi, augmentasi, dan cara training tahap 2 juga sama. YOLO26n sekarang ikut belajar dari gambar OEP; sebelumnya hanya classifier kecil di belakangnya yang belajar.

| Data test (rata-rata 3 seed) | CNN dual-view | YOLO26n dual-view |
|---|---:|---:|
| Accuracy | 78,77% ± 2,13 | 79,14% ± 0,57 |
| Macro F1 | 0,5143 ± 0,0303 | **0,5717 ± 0,0040** |
| Event recall | 0,6531 | **0,6992** |
| Event recall, mode peringatan | 0,7940 | **0,8320** |
| Alarm palsu, mode peringatan (menit per jam) | 9,72 | 9,39 |
| mAP@50 pada COCO | 0,3523 | **0,4634** |
| Accuracy / Macro F1, gabungan 3 seed | 80,40% / 0,5355 | 79,91% / **0,6103** |
| Jumlah parameter | 2.632.974 | 2.601.782 |
| Ukuran FP32 / FP16 / INT8 (MiB) | 10,26 / 5,18 / 2,92 | 10,21 / 5,22 / 2,90 |
| Macro F1 FP32 / FP16 / INT8 | 0,4826 / 0,4819 / 0,2964 | 0,5672 / 0,5680 / 0,5171 |
| Latency GPU FP32 (ms per pasang gambar) | **13,1** | 23,2 |

- Accuracy kedua metode setara dan melewati baseline 73,06%, yaitu model yang selalu menjawab kelas 0.
- YOLO26n lebih baik pada Macro F1 di ketiga seed dan pada bounding box. CNN lebih cepat di GPU.
- INT8 merusak CNN: accuracy turun dari 76,64% menjadi 62,83%. Untuk CNN, gunakan FP16.
- Recall percakapan masih rendah (sekitar 0,4 pada kedua metode). CNN gabungan 3 seed belum pernah menebak kode 5 (ponsel) dengan benar; kode ini hanya muncul 25 detik pada test.
- Bobot awal, arsitektur atau training backbone, dan beberapa pengaturan lain berubah bersamaan, sehingga pengaruh setiap perubahan belum dapat dipisahkan.

### Perkembangan tahap 1 sampai 6 (data test)

| Tahap | Model CNN | Accuracy | Macro F1 | mAP@50 | Model YOLO | Accuracy | Macro F1 | mAP@50 |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1 | Standard CNN, RGB + Sobel + Motion | 72,61% | 0,3479 | - | YOLO11n + MLP | 65,40% | 0,1923 | 0,1820 |
| 2 | Standard CNN, RGB + Sobel | 72,96% | 0,3621 | - | YOLO11n + MLP | 65,29% | 0,3472 | 0,3170 |
| 3 | CNN dua output (B2) | 68,37% | 0,3547 | 0,0005* | YOLO26n + MLP | 64,26% | 0,3136 | 0,3410 |
| 4 | CNN dua output, COCO lalu OEP | 71,78% | 0,3949 | 0,2220 | YOLO26n + MLP | 61,30% | 0,2908 | 0,3684 |
| 5 | Uji attention (tidak terpilih) | 71,98% | 0,3820 | 0,2163 | Uji attention (tidak terpilih) | 62,03% | 0,2793 | 0,3684 |
| 6 | MobileNetV2, bobot ImageNet | **78,77%** | **0,5143** | **0,3523** | YOLO26n dual-view, bobot ImageNet | **79,14%** | **0,5717** | **0,4634** |

Tahap 1 dan 2 memakai satu seed, tahap 3 sampai 6 memakai rata-rata tiga seed. Subset COCO pada tahap 1 sampai 3 berbeda dari tahap 4 sampai 6, sehingga mAP@50 kedua kelompok tidak dapat dibandingkan langsung. Tanda * berarti nilai AP@50 berasal dari pengujian kotak yang berbeda pada tahap 3.

## Hasil tahap 4

Kedua metode memakai data, pembagian peserta, dan metrik yang sama. Keduanya dilatih dari bobot acak dalam dua tahap: belajar mengenali objek dari COCO, lalu belajar enam perilaku dari OEP. Setiap prediksi memakai satu gambar webcam dan satu gambar wearcam.

| Data test | CNN dual-view | YOLO26n + MLP |
|---|---:|---:|
| Accuracy (rata-rata 3 seed) | **71,78% ± 1,50** | 61,30% ± 1,27 |
| Macro F1 (rata-rata 3 seed) | **0,3949 ± 0,0194** | 0,2908 ± 0,0179 |
| Event recall (rata-rata 3 seed) | 0,6233 | **0,7209** |
| Event recall, mode peringatan (rata-rata 3 seed) | 0,7778 | **0,8320** |
| Alarm palsu, mode peringatan (menit per jam) | **13,16** | 16,05 |
| ROC-AUC mencontek atau tidak (gabungan 3 seed) | **0,776** | 0,661 |
| mAP@50 pada COCO | 0,2220 | **0,3684** |
| Ukuran FP32 / INT8 (MiB) | **7,67 / 1,96** | 9,67 / 2,80 |
| Latency GPU FP32 (ms per pasang gambar) | **7,9** | 15,5 |

- CNN lebih baik untuk mengenali perilaku, sedangkan YOLO26n lebih baik untuk menentukan lokasi objek.
- Accuracy CNN masih sedikit di bawah baseline 73,06%, yaitu model yang selalu menjawab kelas 0. Baseline tersebut tidak menangkap satu pun kejadian mencontek.
- Ambang mode peringatan dipilih agar menangkap 80% kejadian pada validation. Pada test, CNN sedikit di bawah target tersebut.
- Kode 5 (ponsel) belum pernah ditebak dengan benar oleh gabungan 3 seed dari kedua metode. Kode ini tidak ada pada validation dan hanya muncul 25 detik pada test.
- mAP@50 diukur pada foto COCO, bukan ruang ujian. Subset COCO dan alat hitungnya berbeda dari tahap 2, sehingga nilainya tidak dapat dibandingkan langsung dengan tabel di bawah.

## Hasil tahap 5

Tahap 5 menguji lapisan attention, yaitu bobot untuk bagian gambar yang penting, bersama label smoothing 0,1. Setiap notebook melatih rancangan lama dan rancangan attention dengan seed 42, memilih berdasarkan Macro F1 validation, lalu melatih rancangan terpilih dengan tiga seed.

| Rancangan (validation, seed 42) | Accuracy | Macro F1 | Event recall | Alarm palsu (menit per jam) |
|---|---:|---:|---:|---:|
| CNN: rata-rata (terpilih) | **77,27%** | **0,5413** | 0,5181 | 6,59 |
| CNN: attention | 76,13% | 0,4876 | **0,6386** | 6,59 |
| YOLO26n: angka deteksi (terpilih) | 57,62% | **0,3729** | **0,6627** | 18,61 |
| YOLO26n: angka deteksi + attention | **67,31%** | 0,3327 | 0,6506 | **16,32** |

| Data test (rata-rata 3 seed) | CNN tahap 4 | CNN tahap 5 | YOLO26n tahap 4 | YOLO26n tahap 5 |
|---|---:|---:|---:|---:|
| Accuracy | 71,78% | 71,98% | 61,30% | 62,03% |
| Macro F1 | 0,3949 | 0,3820 | 0,2908 | 0,2793 |
| Event recall | 0,6233 | 0,6016 | 0,7209 | 0,7236 |
| Event recall, mode peringatan | 0,7778 | 0,7615 | 0,8320 | 0,8835 |
| Alarm palsu, mode peringatan (menit per jam) | 13,16 | 12,26 | 16,05 | 18,66 |
| mAP@50 pada COCO | 0,2220 | 0,2163 | 0,3684 | 0,3684 |

Attention tidak terpilih pada kedua metode karena Macro F1 validation lebih rendah. Rancangan yang dilatih pada tahap 5 pada dasarnya sama dengan tahap 4, sehingga selisih pada test bukan bukti peningkatan. Tahap 4 tetap menjadi acuan untuk model dari bobot acak.

## Ringkasan hasil tahap 2

Bagian ini dan bagian 3 sampai 7 menjelaskan eksperimen sebelumnya (tahap 1 dan 2). Macro F1 validation menghitung lima kelas dengan support, sedangkan test menghitung enam kelas.

| Pencapaian | Hasil |
|---|---|
| Classification terpilih sebelum kompresi | Standard Dual-View CNN, RGB + Sobel, Macro F1 validation 0,4892 dan test 0,3621. |
| Classification dengan Macro F1 validation tertinggi setelah kompresi | Compact student, 0,4921 (test 0,3150), 114.806 parameter, 0,497 MiB. |
| Classification paling kecil pada run optimasi | ONNX INT8, 0,460 MiB (pengurangan 73,58%), Macro F1 validation 0,4920 dan test 0,3607. |
| Pipeline detection terpilih berdasarkan Macro F1 perilaku validation | YOLO11n + MLP, 0,4157 (test 0,3472). |
| Detector FP32 dengan mAP@50:95 tertinggi | FCOS, 0,2060 pada validation dan 0,1903 pada test COCO. Pada run pertama, keduanya masih 0. |
| Kompresi YOLO11n + MLP | INT8 storage, dari 10,177 menjadi 2,748 MiB (pengurangan 72,99%), Macro F1 perilaku test 0,3502. |

Model classification FP32 RGB + Sobel menjadi acuan kualitas sebelum kompresi. FP16 mempertahankan kualitas tersebut hampir secara penuh. Detector FCOS sekarang menghasilkan bounding box yang terukur, tetapi YOLO11n lebih ringan dan memperoleh Macro F1 perilaku lebih tinggi. Semua kandidat masih memiliki kelemahan pada kelas ponsel dan belum diuji pada perangkat embedded fisik.

## 1. Struktur penelitian

| Notebook | Isi |
|---|---|
| [`examwatch_lite_eda.ipynb`](examwatch_lite_eda.ipynb) | Eksplorasi dataset OEP, distribusi enam kelas, durasi, sinkronisasi kamera, kecerahan, perubahan intensitas, dan contoh media. |
| [`examwatch_lite.ipynb`](examwatch_lite.ipynb) | Kode CNN terbaru: CNN dual-view dengan dua output (enam perilaku dan bounding box), tiga seed, evaluasi, dan kompresi. |
| [`examwatch-lite-kaggle.ipynb`](examwatch-lite-kaggle.ipynb) | Classification tahap 1: empat arsitektur, ablation ExamWatch CNN dan kompresi seluruh arsitektur. |
| [`examwatch-lite-kaggle-2.ipynb`](examwatch-lite-kaggle-2.ipynb) | Classification tahap 2: optimasi Standard CNN, pemilihan konfigurasi dan kompresi model terpilih. Sudah dijalankan. |
| [`examwatch_lite_detection.ipynb`](examwatch_lite_detection.ipynb) | Kode YOLO terbaru: YOLO26n dual-view dengan dua output, serta data, metrik, dan tabel hasil yang sama seperti CNN. |
| [`examwatch-lite-detection-kaggle.ipynb`](examwatch-lite-detection-kaggle.ipynb) | Detection tahap 1: baseline YOLO11n dan FCOS (FCOS belum berhasil belajar), beserta kompresinya. |
| [`examwatch-lite-detection-kaggle-2.ipynb`](examwatch-lite-detection-kaggle-2.ipynb) | Detection tahap 2: perluasan COCO, peningkatan resolusi, diagnosis FCOS, uji confidence dan kompresi. Sudah dijalankan. |
| [`examwatch-lite-kaggle-3.ipynb`](examwatch-lite-kaggle-3.ipynb) | Classification tahap 3: CNN dua output dengan tiga cara training. Bounding box belum berhasil belajar. |
| [`examwatch-lite-detection-kaggle-3.ipynb`](examwatch-lite-detection-kaggle-3.ipynb) | Detection tahap 3: YOLO26n dari bobot acak dan MLP perilaku. |
| [`examwatch-lite-kaggle-4.ipynb`](examwatch-lite-kaggle-4.ipynb) | Classification tahap 4: CNN belajar dari COCO, lalu OEP. Bounding box ditebak per sel. |
| [`examwatch-lite-detection-kaggle-4.ipynb`](examwatch-lite-detection-kaggle-4.ipynb) | Detection tahap 4: YOLO26n dan MLP dengan data dan metrik yang sama seperti CNN tahap 4. |
| [`examwatch-lite-kaggle-5.ipynb`](examwatch-lite-kaggle-5.ipynb) | Classification tahap 5: uji attention pada CNN. Rancangan lama tetap terpilih. |
| [`examwatch-lite-detection-kaggle-5.ipynb`](examwatch-lite-detection-kaggle-5.ipynb) | Detection tahap 5: uji attention pada YOLO26n. Rancangan lama tetap terpilih. |
| [`examwatch-lite-kaggle-6.ipynb`](examwatch-lite-kaggle-6.ipynb) | Classification tahap 6: CNN dua output dengan MobileNetV2 dan bobot awal ImageNet. |
| [`examwatch-lite-detection-kaggle-6.ipynb`](examwatch-lite-detection-kaggle-6.ipynb) | Detection tahap 6: YOLO26n dual-view dengan bobot awal ImageNet, seluruh model belajar dari OEP dan COCO. |

### Sumber hasil Kaggle

| Eksperimen | Notebook | Artefak hasil | Versi Kaggle yang diperiksa | Waktu eksekusi notebook |
|---|---|---|---|---|
| Classification tahap 6 | [ExamWatch-Lite](https://www.kaggle.com/code/deanfebrio/examwatch-lite) (privat) | `hasil_cnn.zip` | 37 | - |
| Detection tahap 6 | [ExamWatch-Lite-Detection](https://www.kaggle.com/code/deanfebrio/examwatch-lite-detection) (privat) | `hasil_yolo.zip` | 11 | - |
| Classification tahap 5 | [ExamWatch-Lite](https://www.kaggle.com/code/deanfebrio/examwatch-lite) (privat) | `hasil_cnn.zip` | 36 | - |
| Detection tahap 5 | [ExamWatch-Lite-Detection](https://www.kaggle.com/code/deanfebrio/examwatch-lite-detection) (privat) | `hasil_yolo.zip` | 10 | - |
| Classification tahap 4 | [ExamWatch-Lite](https://www.kaggle.com/code/deanfebrio/examwatch-lite) (privat) | `hasil_cnn.zip` | 35 | - |
| Detection tahap 4 | [ExamWatch-Lite-Detection](https://www.kaggle.com/code/deanfebrio/examwatch-lite-detection) (privat) | `hasil_yolo.zip` | 9 | - |
| Classification tahap 2 | [ExamWatch-Lite](https://www.kaggle.com/code/deanfebrio/examwatch-lite) | [Output](https://www.kaggle.com/code/deanfebrio/examwatch-lite/output) | 30 (`385140489`) | 51 menit 50 detik |
| Detection tahap 2 | [ExamWatch-Lite-Detection](https://www.kaggle.com/code/deanfebrio/examwatch-lite-detection) | [Output](https://www.kaggle.com/code/deanfebrio/examwatch-lite-detection/output) | 4 (`385405780`) | 5 jam 19 menit 15 detik |

Versi dan durasi tahap 2 berasal dari halaman Kaggle yang diperiksa pada 20 Desember 2026. Istilah tahap 1 dan tahap 2 dalam README merujuk pada empat notebook hasil eksekusi yang disimpan dalam repositori, bukan nomor versi otomatis Kaggle. Angka classification juga dapat diperiksa di salinan lokal `kaggle results/classification_1/` dan `kaggle results/classification_2/`. Untuk detection tahap 2, gunakan output sel notebook dan CSV di Kaggle karena unduhan lokal `kaggle results/detection_2/` belum lengkap.

### Daftar isi

- [Dataset](#2-dataset)
- [Metode penelitian](#3-metode-penelitian)
- [Evaluasi performa](#4-evaluasi-performa)
- [Hasil classification](#5-hasil-classification)
- [Hasil object detection](#6-hasil-object-detection)
- [Perbandingan kedua pendekatan dan kandidat deployment](#7-perbandingan-kedua-pendekatan-dan-kandidat-deployment)
- [Cara menjalankan dan artefak](#8-cara-menjalankan-dan-artefak)
- [Eksperimen terdahulu dan batasan](#9-eksperimen-terdahulu-dan-batasan)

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
| Interval anotasi unik | 562 |
| Pasangan dengan overlap antarkelas | 332 |
| Pasangan dengan label eksklusif | 24.804 |
| Pasangan video dengan metadata dan grid timestamp sama | 24 dari 24 |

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

### Distribusi anotasi dan durasi kejadian

| Kode OEP | Baris anotasi | Interval unik | Detik aktif (termasuk overlap) | Peserta | Median durasi interval (detik) | Maksimum (detik) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 18.410 | 24 | n/a | n/a |
| 1 | 192 | 191 | 1.435 | 22 | 4 | 55 |
| 2 | 285 | 285 | 3.628 | 23 | 7 | 115 |
| 3 | 52 | 52 | 1.453 | 9 | 12,5 | 547 |
| 5 | 15 | 15 | 110 | 4 | 3 | 48 |
| 6 | 21 | 19 | 432 | 8 | 21 | 52 |

Kelas 0 memiliki porsi 73,24% dari seluruh timestamp. Kelas ponsel hanya 0,42% secara eksklusif. Tiga baris anotasi merupakan duplikat; penggunaan himpunan kode aktif per timestamp mencegah duplikat tersebut dihitung sebagai sampel baru.

| Kombinasi overlap | Train | Validation | Test | Total (detik) |
|---|---:|---:|---:|---:|
| 1 + 2 | 59 | 149 | 56 | 264 |
| 1 + 3 | 50 | 0 | 0 | 50 |
| 2 + 3 | 1 | 1 | 12 | 14 |
| 5 + 6 | 4 | 0 | 0 | 4 |
| **Total** | **114** | **150** | **68** | **332** |

### Pembagian data OEP

Split dilakukan berdasarkan peserta dengan seed 42, sehingga kedua kamera dari seorang peserta selalu berada pada bagian data yang sama.

| Split | Subject ID | Aktor | Ujian nyata | Pasangan 1 FPS |
|---|---|---:|---:|---:|
| Train | 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 22, 23, 24 | 9 | 5 | 14.493 |
| Validation | 4, 5, 11, 18 | 2 | 2 | 4.298 |
| Test | 1, 2, 10, 19, 20, 21 | 4 | 2 | 6.345 |
| **Total** | **24 peserta** | **15** | **9** | **25.136** |

Kelas ponsel (kode 5) tidak tersedia pada validation dan hanya berasal dari empat peserta. Macro F1 validation untuk pemilihan model dihitung berdasarkan kelas yang memiliki support; test mencakup enam kelas. Pembagian ini dipertahankan untuk konsistensi eksperimen, termasuk peserta test yang pernah dipakai dalam eksperimen terdahulu.

| Split | Durasi asli per kamera (detik) | Sampel multiclass | Sampel biner | Detik positif biner | Jumlah gambar |
|---|---:|---:|---:|---:|---:|
| Train | 14.494,56 | 14.379 | 14.493 | 3.583 | 28.986 |
| Validation | 4.297,92 | 4.148 | 4.298 | 1.384 | 8.596 |
| Test | 6.346,56 | 6.277 | 6.345 | 1.759 | 12.690 |
| Total | 25.139,04 | 24.804 | 25.136 | 6.726 | 50.272 |

### COCO 2017

[COCO 2017](https://cocodataset.org/#download) menyediakan ground truth bounding box untuk melatih detector. Empat kategori yang dipakai adalah `person`, `book`, `cell phone`, dan `tv`. Kategori `tv` digunakan sebagai indikator objek layar, tetapi tidak membuktikan keberadaan monitor komputer atau penggunaan internet.

Notebook detection mengambil subset deterministik dari `train2017` untuk train dan validation, serta `val2017` untuk test. Optimasi memperluas train dari 2.700 menjadi 5.400 gambar dengan prioritas buku dan ponsel, termasuk gambar negatif. ID 450 gambar validation dan 450 gambar test tetap sama. Semua anotasi empat kategori pada gambar terpilih dipertahankan, kecuali gambar dengan crowd target atau kotak tidak valid.

| Kategori objek | Bounding box train tahap 1 | Bounding box train tahap 2 | Validation | Test |
|---|---:|---:|---:|---:|
| `person` | 4.809 | 9.584 | 831 | 869 |
| `book` | 3.021 | 6.408 | 464 | 469 |
| `cell phone` | 943 | 2.185 | 166 | 165 |
| `tv` | 1.018 | 1.840 | 177 | 180 |
| **Total bounding box** | **9.791** | **20.017** | **1.638** | **1.683** |

Subset awal memilih 600 gambar per kategori dan 300 gambar negatif untuk train. Pada tahap 2, terdapat tambahan 350 gambar dengan person, 800 book, 850 cell phone, 400 tv, dan 300 gambar negatif. Kuota mengacu pada pemilihan gambar tanpa pengulangan ID, bukan jumlah bounding box; satu gambar dapat berisi beberapa objek dan kategori. Validation dan test masing-masing memilih 100 gambar per kategori serta 50 gambar negatif.

## 3. Metode penelitian

### Preprocessing dan EDA

FFmpeg mengekstrak kedua kamera pada 1 FPS, JPEG quality 3, mulai timestamp 0. EDA dan classification memakai lebar 320 piksel, optimasi detection memakai lebar 512 piksel langsung dari video sumber. Pasangan webcam dan wearcam dibentuk berdasarkan peserta dan timestamp. Manifest menyimpan kode anotasi asli, indeks kelas dan label biner.

EDA menunjukkan distribusi kelas yang tidak seimbang dan tumpang tindih kecerahan antara interval beranotasi dan di luar anotasi. Analisis perubahan intensitas, durasi kejadian, dan contoh visual dari kedua kamera menjadi dasar pengujian fitur spasial dan temporal.

Hasil EDA kecerahan grayscale terukur pada train dan validation (skala 0 sampai 1):

| Kamera | Label biner | Jumlah frame | Mean | Median | Q1 | Q3 |
|---|---:|---:|---:|---:|---:|---:|
| Webcam | 0 | 13.824 | 0,4964 | 0,4934 | 0,4761 | 0,5188 |
| Webcam | 1 | 4.967 | 0,4918 | 0,4910 | 0,4714 | 0,5125 |
| Wearcam | 0 | 13.824 | 0,4328 | 0,4312 | 0,3937 | 0,4668 |
| Wearcam | 1 | 4.967 | 0,4238 | 0,4211 | 0,3656 | 0,4721 |

Rata-rata perubahan intensitas antardetik pada split yang sama:

| Kode OEP | Webcam | Wearcam |
|---|---:|---:|
| 0 | 0,0289 | 0,1184 |
| 1 | 0,0338 | 0,1528 |
| 2 | 0,0418 | 0,1483 |
| 3 | 0,0210 | 0,0832 |
| 5 | 0,0335 | 0,0914 |
| 6 | 0,0215 | 0,1114 |
| Overlap | 0,0336 | 0,1716 |

Wearcam umumnya mengalami perubahan intensitas lebih besar, tetapi besarnya perubahan saja belum cukup untuk mengenali kelas.

Persentase timestamp eksklusif dengan jendela temporal berpusat pada timestamp yang memiliki label seragam (train dan validation):

| Kode | 1 detik | 3 detik | 5 detik | 9 detik |
|---|---:|---:|---:|---:|
| 0 | 100% | 95,02% | 91,00% | 84,85% |
| 1 | 100% | 76,52% | 60,25% | 39,63% |
| 2 | 100% | 80,56% | 66,68% | 47,64% |
| 3 | 100% | 93,46% | 87,57% | 77,51% |
| 5 | 100% | 85,19% | 76,54% | 61,73% |
| 6 | 100% | 90,74% | 82,02% | 67,03% |

Untuk buku/catatan dan percakapan, kurang dari separuh timestamp eksklusif masih berada dalam jendela seragam pada 9 detik. Jendela panjang dapat mencampur beberapa perilaku yang berbeda. Enam kelas diperiksa secara visual melalui [cuplikan video dan manifest EDA](output/dual_view_eda/) serta plot pada notebook EDA (bagian 11 sampai 19).

| Kode | Peserta | Interval contoh | Video dual-view |
|---|---:|---|---|
| 0 | 22 | 08:21 sampai 08:29 | [Luar anotasi](output/dual_view_eda/clips/class0_subject22_501-509.mp4) |
| 1 | 3 | 06:05 sampai 06:13 | [Buku/catatan](output/dual_view_eda/clips/class1_subject3_365-373.mp4) |
| 2 | 13 | 16:31 sampai 16:39 | [Percakapan](output/dual_view_eda/clips/class2_subject13_991-999.mp4) |
| 3 | 8 | 06:43 sampai 06:51 | [Internet](output/dual_view_eda/clips/class3_subject8_403-411.mp4) |
| 5 | 9 | 08:14 sampai 08:22 | [Ponsel/perangkat lain](output/dual_view_eda/clips/class5_subject9_494-502.mp4) |
| 6 | 7 | 05:08 sampai 05:16 | [Kode 6](output/dual_view_eda/clips/class6_subject7_308-316.mp4) |

Seluruh contoh berasal dari train; label mengikuti anotasi dataset. Data statistik per timestamp tersedia dalam `output/dual_view_eda/paired_manifest.csv` dan `pixel_statistics.csv`.

### A. Dual-view classification

Setiap kamera menggunakan gambar berukuran 192 × 144 dengan lima channel fisik: RGB, Sobel magnitude dan frame difference. RGB berasal dari resize `INTER_AREA`, Sobel dihitung dari grayscale yang dihaluskan menggunakan Gaussian 3 × 3, dengan kernel Sobel 3 × 3 serta magnitude dibagi empat dan dibatasi ke rentang 0 sampai 255. Motion adalah selisih absolut grayscale dari detik sebelumnya; frame awal menggunakan nol. Fitur disimpan sebagai array `uint8` per video dan input model dibagi 255.

```text
Webcam + Wearcam → RGB, Sobel, Motion → Shared CNN encoder
                 → Feature fusion → Classifier → 6 kelas perilaku
```

| Model | Arsitektur |
|---|---|
| Standard Dual-View CNN | Conv2D 32, 64, 128, 256 channel dengan BatchNorm, ReLU, max pooling dan global average pooling; gabungan embedding dua kamera berukuran 512, hidden layer 128, dropout 0,2 dan enam logit. |
| ExamWatch Lightweight CNN | Depthwise-separable convolution, inverted residual dan squeeze-excitation; embedding 128 per kamera. |
| ExamWatch Temporal CNN | Encoder ExamWatch dan temporal Conv1D kernel 3 untuk tiga detik terakhir, kemudian dropout dan klasifikasi. |
| ResNet18 Dual-View | Residual blocks [2, 2, 2, 2], dengan stem lima channel dan embedding 512 per kamera. |

Keempat arsitektur berbagi encoder antara webcam dan wearcam. Tiga arsitektur non-temporal menerima satu timestamp; Temporal CNN menerima tiga timestamp kausal dan mengulang frame awal jika riwayat belum cukup. Representasi masukan adalah `(batch, waktu, 2, channel, 144, 192)`.

| Konfigurasi training classification | Nilai |
|---|---|
| Inisialisasi / seed | Random / 42 |
| Optimizer | AdamW, learning rate 0,001, weight decay 0,0001 |
| Scheduler | CosineAnnealingLR, minimum learning rate 0,00001 |
| Batch size / epoch maksimum / patience | 16 / 50 / 15 |
| Presisi training | AMP FP16 dengan GradScaler, gradient clipping 2,0 |
| Loss default | Weighted CrossEntropy, bobot invers akar frekuensi train dinormalisasi agar rata-rata 1 |
| Augmentasi default | Rotasi acak ±7° secara bersama pada kedua kamera, channel dan urutan frame |
| Pemilihan checkpoint | Macro F1 validation tertinggi |

Bobot loss untuk kode `[0, 1, 2, 3, 5, 6]` adalah `[0,208947; 0,803923; 0,578353; 0,715276; 2,424966; 1,268535]`. Class balancing alternatif menggunakan bobot tersebut pada `WeightedRandomSampler` dengan replacement dan jumlah sampel per epoch tetap, serta CrossEntropy tanpa pembobotan loss.

Notebook tahap 1 membandingkan empat arsitektur dan melakukan ablation fitur pada ExamWatch CNN. Tahap 2 mengoptimalkan Standard CNN secara bertahap: ablation tiga kombinasi fitur dengan lima channel fisik (channel tidak aktif diisi nol), horizontal mirroring probabilitas 0,5, balanced sampling, lalu input native empat channel tanpa padding fitur. Setiap tahap mengambil konfigurasi dengan Macro F1 validation tertinggi sebagai acuan tahap berikutnya. Baseline tahap 2 dilatih ulang dari nol karena run tersebut tidak menemukan artefak lama yang kompatibel.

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

Detector menerima RGB 512 × 384 dan menghasilkan bounding box `xyxy`, label objek serta confidence. Gambar COCO di-letterbox ke ukuran input, koordinat anotasi disesuaikan, dan prediksi dipetakan kembali ke koordinat asli untuk evaluasi ukuran objek. YOLO11n membuat model dari `yolo11n.yaml` dengan empat kelas, tanpa mengunduh bobot pretrained. FCOS memakai ResNet18 `weights=None` dan FPN 128 channel dengan level P3 sampai P7 (stride 8, 16, 32, 64, 128), serta mengeluarkan kandidat kotak degenerat sebelum NMS.

Untuk setiap kategori objek dan kamera, pipeline mengekstrak jumlah deteksi, confidence maksimum, luas kotak relatif, titik pusat (x, y), gerakan regional dan perubahan titik pusat. Fitur empat kategori dari dua kamera dan tiga detik terakhir menghasilkan 168 nilai masukan MLP. MLP belajar dari label perilaku OEP, menggunakan weighted CrossEntropyLoss dan normalisasi berdasarkan train.

Detector dilatih dengan AdamW (weight decay 0,0001), maksimal 50 epoch, patience 15, batch size 8, warmup 3 epoch diikuti cosine annealing, dan checkpoint terbaik berdasarkan validation mAP@50:95. Augmentasi meliputi horizontal flip dengan probabilitas 0,5, scale 0,85 sampai 1,15, translation ±5%, contrast 0,85 sampai 1,15 dan brightness ±0,08 (setelah normalisasi piksel). Koordinat bounding box mengikuti perubahan geometrik. YOLO memakai EMA dengan decay 0,99; FCOS memakai FP32 dan diagnosis assignment serta overfit pada 16 gambar train untuk memilih bias awal regresi. Pemulihan numerik menggunakan rollback epoch dan learning rate lebih rendah; kegagalan belajar tetap dilaporkan. NMS menggunakan IoU 0,5 dengan maksimum 100 hasil per gambar.

MLP menerima vektor 168 fitur (`4 kategori × 7 fitur × 2 kamera × 3 detik`), dilanjutkan `Linear(168, 128)`, ReLU, dropout 0,2, dan `Linear(128, 6)`. Nilai fitur diisi nol jika tidak terdapat objek pada kategori tertentu. Normalisasi mean/std dipelajari hanya dari train. Training MLP menggunakan AdamW, learning rate 0,001, batch size 128, weighted CrossEntropy, maksimum 50 epoch, patience 15 dan seleksi checkpoint berdasarkan validation Macro F1.

MLP membandingkan confidence objek 0,25, 0,10 dan 0,05 berdasarkan validation Macro F1, menggunakan satu kali ekstraksi kandidat detector pada ambang 0,05 untuk train/validation. Test dijalankan setelah pemilihan konfigurasi confidence dan checkpoint. Ambang ini berbeda dengan ambang kandidat 0,001 untuk evaluasi mAP COCO.

### Kompresi model

| Teknik | Classification | Detection |
|---|---|---|
| FP16 | Ekspor TorchScript FP16 untuk inferensi GPU | Penyimpanan bobot FP16, dimuat kembali ke FP32 |
| INT8 | Static post-training quantization ONNX, format QDQ, aktivasi signed INT8 dan bobot per-channel; kalibrasi dari train | Penyimpanan bobot INT8 dengan skala simetris per tensor pada tensor floating-point berdimensi minimal dua, dekuantisasi saat inferensi |
| Channel reduction + knowledge distillation | Student dengan lebar channel 50%, dilatih dari nol dengan 0,5 weighted CE + 0,5 distillation (temperatur 3) | Tidak termasuk dalam eksperimen saat ini |

Kuantisasi classification menggunakan 384 timestamp kalibrasi (64 per kelas train), ONNX opset 17 serta ONNX Runtime CPU. Setiap artefak dievaluasi kembali setelah disimpan dan dimuat. Pada detection, ukuran file mencakup detector, MLP, parameter normalisasi serta metadata. Bobot FP16 dan INT8 storage dieksekusi kembali melalui model FP32, sehingga jumlah parameter dan MACs tidak berubah. Pengujian INT8 penyimpanan pada detector tidak mengukur kecepatan kernel INT8.

## 4. Evaluasi performa

| Aspek | Metrik |
|---|---|
| Klasifikasi enam kelas OEP | Accuracy, macro precision, macro recall, Macro F1, Weighted F1, classification report, confusion matrix |
| Deteksi indikasi perilaku | Binary F1, event recall, menit positif palsu per jam video |
| Object detection pada subset COCO | mAP@50, mAP@50:95, precision, recall, mean matched IoU |
| Efisiensi | Jumlah parameter, MACs Conv/Linear, ukuran artefak dan latensi |
| Kompresi | Accuracy, F1, ukuran, dan latensi sebelum/sesudah; khusus detector juga mAP |

### Protokol dan cara membaca metrik

- Accuracy adalah proporsi prediksi kelas yang benar. Macro precision, recall dan F1 memberi bobot yang sama kepada setiap kelas dengan support. Weighted F1 membobot F1 kelas menurut jumlah sampelnya.
- Macro F1 utama memakai lima kelas pada validation (kode 5 tidak memiliki sampel) dan enam kelas pada test. Notebook tahap 2 juga mencatat `macro_f1_all_classes`, yang memasukkan seluruh enam kelas. Sebagai contoh, Macro F1 validation Standard RGB + Sobel adalah 0,4892 dengan support dan 0,4076 untuk enam kelas.
- Evaluasi biner menggunakan seluruh timestamp, termasuk overlap: ground truth positif apabila setidaknya satu kode anotasi aktif, prediksi positif apabila kelas hasil argmax bukan 0.
- Event recall menghitung proporsi interval positif biner berurutan per peserta yang memiliki minimal satu detik prediksi positif. Terdapat 83 kejadian validation dan 123 kejadian test. Ukuran ini tidak mensyaratkan seluruh durasi atau kelas perilaku terdeteksi dengan benar.
- False positive (FP) menit/jam = `60 × jumlah detik label 0 yang diprediksi positif / jumlah seluruh detik video`. Semakin kecil nilainya, semakin sedikit waktu tinjauan yang salah ditandai.
- mAP@50 dan mAP@50:95 mengukur kualitas bounding box pada COCO menggunakan empat kategori dan COCOeval. mAP@50:95 merata-ratakan AP pada ambang IoU 0,50 sampai 0,95 dengan langkah 0,05. Precision, recall dan matched IoU objek dihitung terpisah dengan confidence minimal 0,25, pencocokan kelas yang sama dan IoU minimal 0,5.
- MiB dihitung dalam satuan 2²⁰ byte; MACs menghitung operasi Conv/Linear melalui forward hook. `pp` berarti poin persentase. Angka tabel dibulatkan dari sumber, sedangkan perubahan dihitung dari nilai asal sebelum pembulatan.

### Lingkungan benchmark

Kaggle mencatat accelerator GPU T4 x2 pada kedua notebook optimasi, dengan log program menunjukkan Tesla T4 (`cuda`, tanpa data parallel eksplisit), PyTorch 2.11.0+cu130, TorchVision 0.26.0+cu130 pada detection, ONNX Runtime 1.32.0 pada classification dan Ultralytics 8.3.161 pada detection.

| Aspek | Classification | Detection + MLP |
|---|---|---|
| Satuan keputusan | Satu pasangan frame, atau tiga pasangan untuk Temporal CNN | Tiga timestamp fitur objek, dengan satu timestamp pendahulu untuk motion |
| Input benchmark | Batch 1 yang sudah diproses; Standard menerima `(1,1,2,5,144,192)` | Delapan gambar RGB dari empat timestamp dan dua kamera |
| Pengulangan terukur | 100 setelah 10 warmup | 30 setelah 5 warmup |
| Cakupan latency | Forward model TorchScript GPU atau ONNX CPU (2 intra-op threads, 1 inter-op thread) | Deteksi, transfer, postprocessing NMS, feature extraction dan MLP pada GPU/CPU |
| Di luar pengukuran | Decoding video, ekstraksi RGB/Sobel/Motion, loading data dan visualisasi | Pembacaan/resizing gambar awal, decoding video dan visualisasi |
| Pelaporan | Median (p50), p95, FPS teoritis `1000 / p50`, memori GPU dan RSS CPU | Median (p50), p95, MACs untuk delapan gambar dan satu MLP |

Benchmark awal FP32 dan benchmark setelah ekspor ulang bisa menghasilkan latensi berbeda walaupun kualitas prediksinya identik. Perbandingan kompresi selalu menggunakan acuan dari benchmark kompresi dengan format dan runtime yang sama. Latensi kedua pendekatan menunjukkan biaya pada implementasi tersebut; cakupan kerjanya berbeda sehingga tidak dapat dipakai sebagai perbandingan kecepatan end-to-end yang setara.

## 5. Hasil classification

Dalam tabel hasil berikut, pasangan angka `V / T` berarti validation / test. Accuracy disajikan dalam persen, F1 dan event recall dalam skala 0 sampai 1.

### 5.1. Empat arsitektur awal (tahap 1)

Hasil aktual dari `kaggle results/classification_1/examwatch-output/output/evaluation/model_comparison.csv`. Metrik multiclass dihitung pada 4.148 sampel validation dan 6.277 sampel test. Semua model menggunakan RGB + Sobel + Motion.

| Model | Accuracy validation | Macro F1 validation | Accuracy test | Macro F1 test | Parameter | MACs (juta) | Ukuran FP32 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard CNN | 73,02% | 0,4290 | 72,61% | 0,3479 | 455.910 | 211,08 | 1,80 |
| ExamWatch CNN | 70,13% | 0,4221 | 64,81% | 0,3189 | 402.358 | 47,11 | 1,84 |
| Temporal CNN | 69,14% | 0,4407 | 58,16% | 0,2818 | 467.894 | 141,34 | 2,09 |
| ResNet18 | 67,50% | 0,4137 | 64,33% | 0,3439 | 11.314.758 | 2.135,79 | 43,38 |

| Model | Macro precision V / T | Macro recall V / T | Weighted F1 V / T | Binary F1 V / T | Event recall V / T | FP menit/jam V / T |
|---|---|---|---|---|---|---|
| Standard | 0,6056 / 0,3568 | 0,4504 / 0,3450 | 0,6900 / 0,7168 | 0,4626 / 0,5233 | 0,4940 / 0,6179 | 3,04 / 5,97 |
| ExamWatch | 0,4690 / 0,3140 | 0,4684 / 0,3478 | 0,6728 / 0,6652 | 0,4390 / 0,4588 | 0,5301 / 0,6504 | 5,50 / 10,71 |
| Temporal | 0,6056 / 0,2726 | 0,4617 / 0,3279 | 0,6894 / 0,6068 | 0,5436 / 0,4946 | 0,8072 / 0,8211 | 9,21 / 18,48 |
| ResNet18 | 0,4345 / 0,3368 | 0,4887 / 0,4084 | 0,6708 / 0,6650 | 0,5122 / 0,4663 | 0,6747 / 0,5935 | 8,66 / 11,70 |

| Model | Best epoch | Epoch dijalankan | Training (detik) | Latency GPU p50 / p95 (ms) |
|---|---:|---:|---:|---|
| Standard | 15 | 30 | 346,4 | 0,797 / 0,814 |
| ExamWatch | 15 | 30 | 702,7 | 1,920 / 3,996 |
| Temporal | 5 | 20 | 676,1 | 1,904 / 2,129 |
| ResNet18 | 13 | 28 | 1.163,3 | 3,485 / 3,530 |

Temporal CNN memperoleh Macro F1 validation tertinggi pada run ini dan menangkap 101 dari 123 kejadian test, tetapi Macro F1 test turun menjadi 0,2818 dan durasi false positive mencapai 18,48 menit/jam. Standard CNN memiliki accuracy dan Macro F1 test tertinggi di antara empat model asli, sedangkan ExamWatch memiliki kebutuhan MAC paling rendah. ResNet18 menggunakan 11,3 juta parameter tetapi belum memberi keunggulan kualitas yang sebanding dengan biaya komputasinya.

### 5.2. Ablation fitur ExamWatch CNN (tahap 1)

| Fitur | Accuracy V / T (%) | Macro F1 V / T | Binary F1 V / T | Event recall V / T | FP menit/jam V / T |
|---|---|---|---|---|---|
| RGB | 70,59 / 66,66 | 0,4308 / 0,3544 | 0,4569 / 0,5169 | 0,6024 / 0,7317 | 4,91 / 10,90 |
| RGB + Sobel | 69,19 / 67,47 | 0,4194 / 0,3353 | 0,4884 / 0,5145 | 0,6867 / 0,6748 | 7,55 / 9,68 |
| RGB + Sobel + Motion | 70,13 / 64,81 | 0,4221 / 0,3189 | 0,4390 / 0,4588 | 0,5301 / 0,6504 | 5,50 / 10,71 |

Pada ExamWatch CNN, RGB saja memperoleh Macro F1 terbaik pada kedua split. Penambahan Sobel meningkatkan event recall validation tetapi menurunkan Macro F1; penambahan Motion juga belum memberi keuntungan konsisten. Hasil ini menjadi alasan untuk mengulangi ablation pada arsitektur Standard, karena efek fitur dapat berbeda menurut arsitektur.

### 5.3. Seluruh varian kompresi empat arsitektur (tahap 1)

Sumber: `evaluation/compression_comparison.csv` pada `classification_1`. FP32/FP16 dan student menggunakan TorchScript GPU; ONNX FP32 dan INT8 menggunakan ONNX Runtime CPU. Pengurangan ukuran dihitung terhadap FP32 dengan runtime yang sama. Kolom MACs menggunakan satuan juta.

| Arsitektur | Varian | Accuracy V / T (%) | Macro F1 V / T | Parameter | MACs (juta) | MiB | Latency p50 (ms) | Ukuran turun (%) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Standard | FP32 | 73,02 / 72,61 | 0,4290 / 0,3479 | 455.910 | 211,08 | 1,800 | 0,423 | 0 |
| Standard | FP16 | 73,02 / 72,63 | 0,4290 / 0,3481 | 455.910 | 211,08 | 0,926 | 0,562 | 48,56 |
| Standard | ONNX FP32 | 73,02 / 72,61 | 0,4290 / 0,3479 | 455.910 | 211,08 | 1,742 | 2,050 | 0 |
| Standard | INT8 | 74,16 / 73,24 | 0,4448 / 0,3176 | 455.910 | 211,08 | 0,460 | 2,547 | 73,58 |
| Standard | Student | 73,46 / 69,17 | 0,4536 / 0,3105 | 114.806 | 57,75 | 0,497 | 0,414 | 72,37 |
| ExamWatch | FP32 | 70,13 / 64,81 | 0,4221 / 0,3189 | 402.358 | 47,11 | 1,841 | 1,796 | 0 |
| ExamWatch | FP16 | 70,18 / 64,82 | 0,4227 / 0,3190 | 402.358 | 47,11 | 1,049 | 2,119 | 43,00 |
| ExamWatch | ONNX FP32 | 70,13 / 64,81 | 0,4221 / 0,3189 | 402.358 | 47,11 | 1,544 | 1,088 | 0 |
| ExamWatch | INT8 | 71,19 / 64,52 | 0,4246 / 0,2805 | 402.358 | 47,11 | 0,562 | 2,793 | 63,57 |
| ExamWatch | Student | 72,81 / 68,54 | 0,4315 / 0,3462 | 106.998 | 16,35 | 0,705 | 1,810 | 61,70 |
| Temporal | FP32 | 69,14 / 58,16 | 0,4407 / 0,2818 | 467.894 | 141,34 | 2,092 | 1,874 | 0 |
| Temporal | FP16 | 69,19 / 58,12 | 0,4416 / 0,2789 | 467.894 | 141,34 | 1,175 | 2,304 | 43,84 |
| Temporal | ONNX FP32 | 69,14 / 58,16 | 0,4407 / 0,2818 | 467.894 | 141,34 | 1,794 | 2,697 | 0 |
| Temporal | INT8 | 67,45 / 56,91 | 0,4342 / 0,2786 | 467.894 | 141,34 | 0,625 | 6,834 | 65,16 |
| Temporal | Student | 69,67 / 67,58 | 0,4060 / 0,3516 | 123.382 | 49,05 | 0,768 | 1,964 | 63,28 |
| ResNet18 | FP32 | 67,50 / 64,33 | 0,4137 / 0,3439 | 11.314.758 | 2.135,79 | 43,381 | 3,485 | 0 |
| ResNet18 | FP16 | 67,50 / 64,35 | 0,4137 / 0,3439 | 11.314.758 | 2.135,79 | 21,772 | 1,599 | 49,81 |
| ResNet18 | ONNX FP32 | 67,50 / 64,33 | 0,4137 / 0,3439 | 11.314.758 | 2.135,79 | 43,156 | 21,774 | 0 |
| ResNet18 | INT8 | 67,62 / 64,58 | 0,4130 / 0,3439 | 11.314.758 | 2.135,79 | 10,919 | 23,848 | 74,70 |
| ResNet18 | Student | 70,76 / 65,17 | 0,4248 / 0,3204 | 2.835.238 | 588,14 | 11,016 | 2,243 | 74,61 |

Evaluasi biner seluruh varian tahap 1 (V / T). Metrik ONNX FP32 sama dengan FP32 TorchScript pada tabel ini.

| Arsitektur | Varian | Binary F1 V / T | Event recall V / T |
|---|---|---|---|
| Standard | FP32 / ONNX FP32 | 0,4626 / 0,5233 | 0,4940 / 0,6179 |
| Standard | FP16 | 0,4626 / 0,5230 | 0,4940 / 0,6179 |
| Standard | INT8 | 0,4495 / 0,5072 | 0,4940 / 0,5691 |
| Standard | Student | 0,4738 / 0,5472 | 0,5542 / 0,7236 |
| ExamWatch | FP32 / ONNX FP32 | 0,4390 / 0,4588 | 0,5301 / 0,6504 |
| ExamWatch | FP16 | 0,4394 / 0,4585 | 0,5301 / 0,6504 |
| ExamWatch | INT8 | 0,4105 / 0,4171 | 0,5181 / 0,5772 |
| ExamWatch | Student | 0,4400 / 0,4430 | 0,6145 / 0,6829 |
| Temporal | FP32 / ONNX FP32 | 0,5436 / 0,4946 | 0,8072 / 0,8211 |
| Temporal | FP16 | 0,5450 / 0,4933 | 0,8072 / 0,8130 |
| Temporal | INT8 | 0,5323 / 0,4880 | 0,8313 / 0,8293 |
| Temporal | Student | 0,4939 / 0,5014 | 0,6024 / 0,6423 |
| ResNet18 | FP32 / ONNX FP32 | 0,5122 / 0,4663 | 0,6747 / 0,5935 |
| ResNet18 | FP16 | 0,5122 / 0,4665 | 0,6747 / 0,5935 |
| ResNet18 | INT8 | 0,5103 / 0,4598 | 0,6627 / 0,5691 |
| ResNet18 | Student | 0,5178 / 0,5095 | 0,6867 / 0,6829 |

Standard Student menempati urutan pertama pada ranking validation tahap 1. ExamWatch Student memiliki MACs paling rendah (16,35 juta), sekaligus meningkatkan Macro F1 test dari 0,3189 menjadi 0,3462. Temporal Student memperbaiki Macro F1 test dari 0,2818 menjadi 0,3516, tetapi turun pada validation. Semua ONNX INT8 pada tahap ini lebih kecil, namun lebih lambat daripada ONNX FP32 di CPU Kaggle. FP16 ResNet18 memberi speedup sekitar 2,18×, sedangkan FP16 Standard, ExamWatch dan Temporal lebih lambat dari TorchScript FP32 masing-masing pada benchmark tahap 1.

### 5.4. Optimasi Standard CNN (tahap 2)

Sumber: `examwatch-lite-kaggle-2.ipynb` bagian 7 sampai 9 dan `classification_2/examwatch-output/output/evaluation/model_comparison.csv`. Baseline pada tabel adalah hasil training ulang tahap 2, sehingga perbandingan ablation menggunakan hasil baseline tersebut.

| Konfigurasi | Fitur aktif / channel input | Rotasi | Mirror | Sampling dan loss |
|---|---|---|---|---|
| `model1_standard_cnn` | RGB + Sobel + Motion / 5 | ±7° | 0 | Shuffle, weighted CE |
| `ablation_rgb` | RGB / 5 | ±7° | 0 | Shuffle, weighted CE |
| `ablation_rgb_sobel` | RGB + Sobel / 5 | ±7° | 0 | Shuffle, weighted CE |
| `rotation_mirror` | RGB + Sobel / 5 | ±7° | 0,5 | Shuffle, weighted CE |
| `balanced_sampling` | RGB + Sobel / 5 | ±7° | 0 | Weighted sampler, CE biasa |
| `native_input` | RGB + Sobel / 4 | ±7° | 0 | Shuffle, weighted CE |

| Konfigurasi | Accuracy V / T (%) | Macro F1 V / T | Macro precision V / T | Macro recall V / T | Weighted F1 V / T |
|---|---|---|---|---|---|
| Baseline RGB + Sobel + Motion | 74,32 / 73,09 | 0,4532 / 0,3912 | 0,6153 / 0,3822 | 0,4144 / 0,4522 | 0,6913 / 0,7223 |
| RGB | 62,10 / 53,29 | 0,4105 / 0,3179 | 0,4759 / 0,3002 | 0,5187 / 0,4542 | 0,6238 / 0,5755 |
| **RGB + Sobel** | 75,72 / 72,96 | **0,4892** / 0,3621 | 0,7117 / 0,3793 | 0,4391 / 0,3490 | 0,7117 / 0,7205 |
| Rotation + mirror | 65,12 / 66,78 | 0,3706 / 0,3299 | 0,4719 / 0,3190 | 0,4387 / 0,3824 | 0,6313 / 0,6668 |
| Balanced sampling | 73,41 / 58,32 | 0,4750 / 0,2952 | 0,6258 / 0,2954 | 0,4213 / 0,3217 | 0,7106 / 0,6136 |
| Native input 4 channel | 74,49 / 70,48 | 0,4633 / 0,3680 | 0,5462 / 0,3528 | 0,4737 / 0,3893 | 0,7165 / 0,7110 |

| Konfigurasi | Binary precision V / T | Binary recall V / T | Binary F1 V / T | Kejadian ditemukan V / T | FP menit/jam V / T |
|---|---|---|---|---|---|
| Baseline RGB + Sobel + Motion | 0,7557 / 0,5758 | 0,2637 / 0,4901 | 0,3910 / 0,5295 | 35/83 ; 70/123 | 1,65 / 6,00 |
| RGB | 0,4701 / 0,3651 | 0,5108 / 0,6839 | 0,4896 / 0,4761 | 55/83 ; 101/123 | 11,13 / 19,78 |
| RGB + Sobel | 0,8022 / 0,5625 | 0,3223 / 0,4810 | 0,4598 / 0,5185 | 40/83 ; 74/123 | 1,54 / 6,22 |
| Rotation + mirror | 0,4759 / 0,4782 | 0,3353 / 0,4684 | 0,3934 / 0,4733 | 44/83 ; 80/123 | 7,13 / 8,50 |
| Balanced sampling | 0,6637 / 0,4074 | 0,3793 / 0,6993 | 0,4828 / 0,5149 | 57/83 ; 90/123 | 3,71 / 16,92 |
| Native input 4 channel | 0,7216 / 0,5250 | 0,3952 / 0,5856 | 0,5107 / 0,5536 | 54/83 ; 77/123 | 2,95 / 8,81 |

| Konfigurasi | Best epoch / total | Training (detik) | Parameter | MACs (juta) | Ukuran (MiB) | Latency awal GPU (ms) |
|---|---|---:|---:|---:|---:|---:|
| Baseline RGB + Sobel + Motion | 15 / 30 | 349,8 | 455.910 | 211,08 | 1,800 | 0,454 |
| RGB | 6 / 21 | 248,3 | 455.910 | 211,08 | 1,800 | 0,496 |
| RGB + Sobel | 13 / 28 | 325,3 | 455.910 | 211,08 | 1,800 | 0,455 |
| Rotation + mirror | 21 / 36 | 416,1 | 455.910 | 211,08 | 1,800 | 0,451 |
| Balanced sampling | 12 / 27 | 315,8 | 455.910 | 211,08 | 1,800 | 0,440 |
| Native input 4 channel | 26 / 41 | 442,5 | 455.622 | 207,09 | 1,799 | 0,455 |

Seluruh training di atas berhenti karena patience. Hasil dan keputusan ablation:

1. RGB + Sobel menaikkan Macro F1 validation sebesar 3,60 pp dari baseline lima fitur (0,4532 menjadi 0,4892). Namun Macro F1 test baseline dengan Motion masih lebih tinggi (0,3912 dibanding 0,3621). Pilihan fitur tetap mengikuti validation.
2. Horizontal mirroring menurunkan Macro F1 validation sebesar 11,86 pp dibanding rotasi saja, serta meningkatkan false positive dari 1,54 menjadi 7,13 menit/jam. Mirror tidak dipakai pada konfigurasi terpilih.
3. Balanced sampling meningkatkan event recall validation dari 48,19% menjadi 68,67%, tetapi Macro F1 validation turun sebesar 1,42 pp dan false positive test naik menjadi 16,92 menit/jam. Shuffle dengan weighted CE dipertahankan.
4. Native input empat channel mengurangi 288 parameter dan sekitar 1,89% MACs. Macro F1 validation turun 2,58 pp; test Macro F1 dan binary F1 sedikit lebih tinggi. Lima channel fisik dengan Motion nol tetap dipilih sesuai aturan seleksi.

Konfigurasi yang tercatat dalam `selected_model.json` adalah `ablation_rgb_sobel`: `channels=4`, `input_channels=5`, `mirror_probability=0.0`, `sampling=shuffle`, checkpoint `models/ablation_rgb_sobel/best.pt`. Semua keputusan di atas merupakan hasil run seed 42, sehingga efek kecil antar konfigurasi masih perlu diuji berulang sebelum digeneralisasi.

### 5.5. Kompresi konfigurasi terpilih (tahap 2)

| Varian | Runtime | Accuracy V / T (%) | Macro F1 V / T | Weighted F1 V / T | Binary F1 V / T |
|---|---|---|---|---|---|
| FP32 | TorchScript GPU | 75,72 / 72,96 | 0,4892 / 0,3621 | 0,7117 / 0,7205 | 0,4598 / 0,5185 |
| FP16 | TorchScript GPU | 75,72 / 72,98 | 0,4892 / 0,3623 | 0,7117 / 0,7206 | 0,4598 / 0,5187 |
| ONNX FP32 | ONNX CPU | 75,72 / 72,96 | 0,4892 / 0,3621 | 0,7117 / 0,7205 | 0,4598 / 0,5185 |
| INT8 | ONNX CPU | 76,21 / 73,92 | 0,4920 / 0,3607 | 0,7141 / 0,7250 | 0,4413 / 0,5148 |
| Compact student | TorchScript GPU | 73,82 / 67,36 | 0,4921 / 0,3150 | 0,7102 / 0,6826 | 0,5184 / 0,4966 |

| Varian | Event recall V / T | Kejadian ditemukan V / T | FP menit/jam V / T |
|---|---|---|---|
| FP32 / ONNX FP32 | 0,4819 / 0,6016 | 40/83 ; 74/123 | 1,54 / 6,22 |
| FP16 | 0,4819 / 0,6016 | 40/83 ; 74/123 | 1,54 / 6,21 |
| INT8 | 0,4699 / 0,5935 | 39/83 ; 73/123 | 1,14 / 5,44 |
| Student | 0,6024 / 0,7724 | 50/83 ; 95/123 | 4,06 / 11,28 |

| Varian | Parameter | MACs (juta) | Ukuran (MiB) | Reduksi ukuran | Latency p50 / p95 (ms) | Speedup terhadap acuan |
|---|---:|---:|---:|---:|---|---:|
| FP32 | 455.910 | 211,08 | 1,800 | 0% | 0,806 / 0,832 | 1,000× |
| FP16 | 455.910 | 211,08 | 0,926 | 48,58% | 0,610 / 0,649 | 1,321× |
| ONNX FP32 | 455.910 | 211,08 | 1,742 | 0% | 2,453 / 2,722 | 1,000× |
| INT8 | 455.910 | 211,08 | 0,460 | 73,58% | 2,939 / 3,398 | 0,834× |
| Student | 114.806 | 57,75 | 0,497 | 72,38% | 0,456 / 0,573 | 1,769× |

| Varian | Acuan | Perubahan accuracy V / T (pp) | Perubahan Macro F1 V / T (pp) | Ukuran sebelum → sesudah (MiB) | Latency sebelumnya → sesudah (ms) |
|---|---|---|---|---|---|
| FP16 | TorchScript FP32 | 0,000 / +0,016 | 0,000 / +0,012 | 1,800 → 0,926 | 0,806 → 0,610 |
| INT8 | ONNX FP32 | +0,482 / +0,956 | +0,287 / -0,140 | 1,742 → 0,460 | 2,453 → 2,939 |
| Student | TorchScript FP32 | -1,905 / -5,608 | +0,294 / -4,715 | 1,800 → 0,497 | 0,806 → 0,456 |

Pengukuran memori pada benchmark yang sama:

| Varian | Peak GPU (MiB) | Peak GPU tambahan (MiB) | RSS proses CPU (MiB) |
|---|---:|---:|---:|
| FP32 | 24,37 | 3,44 | n/a |
| FP16 | 20,55 | 1,90 | n/a |
| ONNX FP32 | n/a | n/a | 2.275,14 |
| INT8 | n/a | n/a | 2.309,91 |
| Student | 21,13 | 1,69 | n/a |

RSS adalah memori seluruh proses notebook pada saat pengukuran, sehingga angka tersebut tidak dapat diartikan sebagai kebutuhan RAM model saja. ONNX INT8 menguantisasi bobot pada 6 dari 6 operasi Conv/Gemm/MatMul yang memenuhi syarat.

Compact student menggunakan encoder 16, 32, 64, 128 channel dan hidden layer 64. Training selesai setelah 20 epoch dengan best epoch 5, waktu 247,1 detik. Parameter turun 74,82% dan MACs 72,64%; student memiliki latency GPU terendah di antara varian kompresi tahap 2. Ranking validation adalah student, INT8, FP16, FP32. Selisih Macro F1 student dan INT8 hanya sekitar 0,00007, sedangkan student kehilangan 4,71 pp Macro F1 pada test terhadap teacher. Student lebih baik untuk cakupan kejadian test (95/123 dibanding 74/123), dengan tambahan false positive. FP16 mempertahankan kualitas dengan pengurangan ukuran dan latency GPU; INT8 memberi ukuran terkecil dan sedikit penurunan Macro F1 test, tetapi latency CPU meningkat sekitar 19,84%.

### 5.6. Evaluasi per kelas dan peserta

F1-score per kode OEP untuk seluruh varian terpilih (V / T). Tanda `n/a` berarti kelas tersebut tidak tersedia pada validation; tabel ranking Macro F1 utama mengabaikan kelas tanpa support.

| Kode | FP32 / ONNX FP32 | FP16 | INT8 | Student |
|---|---|---|---|---|
| 0 | 0,8515 / 0,8345 | 0,8515 / 0,8346 | 0,8535 / 0,8417 | 0,8371 / 0,7759 |
| 1 | 0,4463 / 0,3369 | 0,4463 / 0,3375 | 0,4324 / 0,3209 | 0,4623 / 0,4117 |
| 2 | 0,3353 / 0,4698 | 0,3353 / 0,4698 | 0,3286 / 0,4734 | 0,3690 / 0,5162 |
| 3 | 0,5138 / 0,2752 | 0,5138 / 0,2752 | 0,5501 / 0,2454 | 0,5557 / 0,0508 |
| 5 | n/a / 0,0000 | n/a / 0,0000 | n/a / 0,0000 | n/a / 0,0000 |
| 6 | 0,2989 / 0,2564 | 0,2989 / 0,2564 | 0,2955 / 0,2830 | 0,2364 / 0,1353 |

Classification report test model terpilih FP32:

| Kode | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 | 0,8136 | 0,8565 | 0,8345 | 4.586 |
| 1 | 0,3884 | 0,2975 | 0,3369 | 316 |
| 2 | 0,4951 | 0,4470 | 0,4698 | 1.123 |
| 3 | 0,3106 | 0,2470 | 0,2752 | 166 |
| 5 | 0,0000 | 0,0000 | 0,0000 | 25 |
| 6 | 0,2679 | 0,2459 | 0,2564 | 61 |

Confusion matrix test Standard RGB + Sobel FP32 (baris ground truth, kolom prediksi), dihitung dari `compression/ablation_rgb_sobel/fp32/test_predictions.csv` pada sampel eksklusif:

| Aktual / Prediksi | 0 | 1 | 2 | 3 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3.928 | 87 | 502 | 31 | 0 | 38 |
| 1 | 158 | 94 | 10 | 53 | 0 | 1 |
| 2 | 546 | 61 | 502 | 7 | 5 | 2 |
| 3 | 125 | 0 | 0 | 41 | 0 | 0 |
| 5 | 25 | 0 | 0 | 0 | 0 | 0 |
| 6 | 46 | 0 | 0 | 0 | 0 | 15 |

Sebanyak 546 sampel percakapan dan 125 sampel internet diprediksi sebagai kelas 0. Semua 25 sampel ponsel juga diprediksi sebagai kelas 0. Sebaliknya, 502 sampel luar anotasi diprediksi sebagai percakapan. Ini menjelaskan mengapa accuracy agregat mendekati majority baseline walaupun model sudah menangkap sebagian perilaku minoritas.

Seluruh empat arsitektur utama dan varian kompresinya pada tahap 1, serta enam konfigurasi Standard CNN dan varian kompresi terpilih pada tahap 2, memiliki F1 test nol untuk ponsel. Penurunan student terutama terlihat pada internet dan kode 6, meskipun buku/catatan dan percakapan justru membaik pada test.

| Split | Subject | Sampel eksklusif | Accuracy FP32 (%) | Macro F1 FP32 | Macro F1 INT8 | Macro F1 student |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 4 | 879 | 83,05 | 0,3972 | 0,3932 | 0,5401 |
| Validation | 5 | 856 | 77,45 | 0,4918 | 0,5030 | 0,5778 |
| Validation | 11 | 1.055 | 93,74 | 0,7861 | 0,7861 | 0,8092 |
| Validation | 18 | 1.358 | 55,89 | 0,3231 | 0,3201 | 0,3387 |
| Test | 1 | 852 | 75,35 | 0,4635 | 0,4658 | 0,3808 |
| Test | 2 | 960 | 73,85 | 0,3177 | 0,3023 | 0,2695 |
| Test | 10 | 1.528 | 77,81 | 0,5058 | 0,5092 | 0,5113 |
| Test | 19 | 1.096 | 61,68 | 0,4596 | 0,4746 | 0,5056 |
| Test | 20 | 928 | 94,72 | 0,3624 | 0,3637 | 0,3431 |
| Test | 21 | 913 | 53,12 | 0,3054 | 0,3152 | 0,3447 |

Macro F1 per peserta dihitung berdasarkan kelas yang ada pada peserta tersebut, sehingga jumlah kelas tidak selalu sama. Accuracy tinggi pada subject20 (94,72%) masih disertai Macro F1 0,3624 karena label tidak seimbang. Pada validation, subject18 menunjukkan accuracy dan Macro F1 FP32 terendah. Perbedaan antarpeserta ini menunjukkan batas generalisasi model pada kondisi ujian yang beragam.

## 6. Hasil object detection

### 6.1. Baseline detector (tahap 1)

Sumber: [`examwatch-lite-detection-kaggle.ipynb`](examwatch-lite-detection-kaggle.ipynb), bagian 6 sampai 12. Run ini memakai COCO train 2.700 gambar, input 320 × 240 (YOLO diberi padding menjadi 320 × 320) dan confidence fitur MLP 0,25.

| Detector | Split | mAP@50 | mAP@50:95 | Precision objek | Recall objek | Mean matched IoU | Accuracy OEP (%) | Macro F1 OEP | Binary F1 | Event recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | Validation | 0,1983 | 0,0952 | 0,5794 | 0,1893 | 0,7506 | 63,07 | 0,3147 | 0,3525 | 0,6867 |
| YOLO11n | Test | 0,1820 | 0,0859 | 0,6196 | 0,1693 | 0,7519 | 65,40 | 0,1923 | 0,2921 | 0,5528 |
| FCOS | Validation | 0 | 0 | 0 | 0 | n/a | 70,25 | 0,1651 | 0 | 0 |
| FCOS | Test | 0 | 0 | 0 | 0 | n/a | 73,06 | 0,1407 | 0 | 0 |

| Detector | Best epoch / total | Parameter pipeline | MACs (miliar) | FP32 (MiB) | Latency p50 (ms) |
|---|---|---:|---:|---:|---:|
| YOLO11n | 32 / 47 | 2.613.026 | 6,314 | 10,175 | 28,483 |
| FCOS | 1 / 16 | 13.245.007 | 42,235 | 50,619 | 62,254 |

Kedua detector berhenti karena patience. FCOS tidak berhasil menghasilkan true positive objek pada validation maupun test (FN 1.638 dan 1.683). Pipeline FCOS + MLP hanya memprediksi kelas mayoritas dan tidak menemukan satu kejadian OEP pun. Accuracy FCOS yang tampak tinggi sama dengan majority baseline. Nilai ini menjadi dasar diagnosis ulang, bukan bukti keberhasilan deteksi.

Hasil kompresi historis (validation / test; acuan FP32 pada tabel di atas):

| Detector | Varian | Accuracy OEP V / T (%) | Macro F1 OEP V / T | mAP@50 V / T | mAP@50:95 V / T | MiB | Reduksi ukuran | Latency (ms) |
|---|---|---|---|---|---|---:|---:|---:|
| YOLO11n | FP16 storage | 63,09 / 65,43 | 0,3147 / 0,1923 | 0,1986 / 0,1821 | 0,0954 / 0,0860 | 5,163 | 49,26% | 29,451 |
| YOLO11n | INT8 storage | 63,38 / 65,17 | 0,3163 / 0,1928 | 0,1956 / 0,1798 | 0,0936 / 0,0850 | 2,747 | 73,00% | 29,744 |
| FCOS | FP16 storage | 70,25 / 73,06 | 0,1651 / 0,1407 | 0 / 0 | 0 / 0 | 25,339 | 49,94% | 61,135 |
| FCOS | INT8 storage | 70,25 / 73,06 | 0,1651 / 0,1407 | 0 / 0 | 0 / 0 | 12,766 | 74,78% | 60,881 |

Kompresi berhasil mengurangi penyimpanan pada kedua detektor, tetapi kualitas FCOS tetap sama dengan baseline mayoritas. Hasil lengkap validation dan test tersimpan di bagian 10 notebook tahap 1.

### 6.2. Diagnosis FCOS dan perubahan pada tahap 2

| Perubahan | Tahap 1 | Tahap 2 |
|---|---|---|
| COCO train / validation / test | 2.700 / 450 / 450 | 5.400 / 450 / 450 |
| Resolusi input | 320 × 240 | 512 × 384 |
| Augmentasi detector | Horizontal flip | Flip, scale, translation, brightness/contrast |
| Scheduler | Cosine annealing tanpa warmup | Warmup 3 epoch dan cosine annealing |
| EMA YOLO | Tidak | Ya, decay 0,99 |
| FCOS | Inisialisasi awal tanpa probe | Diagnosis assignment, bias regresi, penolakan kotak degenerat sebelum NMS |
| Confidence fitur MLP | 0,25 | 0,25 / 0,10 / 0,05, dipilih dari validation |
| Evaluasi AP | Koordinat canvas resize | Koordinat asli COCO dengan AP ukuran kecil/sedang/besar |

Probe diagnosis FCOS menggunakan 16 gambar train (empat gambar unik per kategori yang memiliki bounding box minimal 16 × 16 pada input). Assignment positif tersedia pada semua kategori. Dua inisialisasi bias regresi diuji; bobot hasil probe tidak dipakai sebagai bobot awal training utama.

| Metrik probe train | Bias 0,0 | Bias 1,0 |
|---|---:|---:|
| Rata-rata positive locations awal | 172,25 | 172,25 |
| Fraksi jarak regresi awal nol | 55,980% | 0,073% |
| Fraksi kotak degenerat awal | 37,877% | 0% |
| mAP@50 | 0,885 | 0,849 |
| mAP@50:95 | 0,579 | 0,591 |
| Precision objek | 0,4353 | 0,5882 |
| Recall objek | 0,8605 | 0,8140 |
| Mean matched IoU | 0,8206 | 0,8359 |

Bias 1,0 dipilih berdasarkan mAP@50:95 probe yang lebih tinggi dan kotak awal yang tidak degenerat. Probe membuktikan bahwa arsitektur dapat mempelajari subset kecil; hasil tersebut bukan mAP generalisasi COCO. Training utama kemudian dijalankan dari bobot acak dengan bias terpilih.

### 6.3. Hasil detector setelah optimasi (tahap 2)

Sumber: [`examwatch-lite-detection-kaggle-2.ipynb`](examwatch-lite-detection-kaggle-2.ipynb), bagian 5.2, 6 sampai 8 dan `detection_output/detector_comparison.csv` pada Kaggle.

| Detector | Best epoch | Epoch dijalankan | Alasan berhenti | Waktu training detector (detik) |
|---|---:|---:|---|---:|
| YOLO11n | 43 | 50 | Completed epochs | 3.900,5 |
| FCOS | 34 | 49 | Patience | 7.923,1 |

| Detector | Split | mAP@50 | mAP@50:95 | Precision objek | Recall objek | Mean matched IoU | TP / FP / FN |
|---|---|---:|---:|---:|---:|---:|---|
| YOLO11n | Validation | 0,3321 | 0,1966 | 0,6727 | 0,2949 | 0,7996 | 483 / 235 / 1.155 |
| YOLO11n | Test | 0,3170 | 0,1869 | 0,6771 | 0,2816 | 0,8028 | 474 / 226 / 1.209 |
| FCOS | Validation | 0,3582 | 0,2060 | 0,0967 | 0,5598 | 0,7492 | 917 / 8.563 / 721 |
| FCOS | Test | 0,3451 | 0,1903 | 0,0960 | 0,5544 | 0,7397 | 933 / 8.782 / 750 |

| Detector | Split | AP small | AP medium | AP large |
|---|---|---:|---:|---:|
| YOLO11n | Validation | 0,0099 | 0,1689 | 0,3073 |
| YOLO11n | Test | 0,0098 | 0,1526 | 0,3095 |
| FCOS | Validation | 0,0426 | 0,1747 | 0,3462 |
| FCOS | Test | 0,0220 | 0,1705 | 0,3061 |

FCOS memperoleh mAP lebih tinggi dan recall hampir dua kali lipat YOLO11n, tetapi menghasilkan banyak false positive pada confidence 0,25. YOLO11n memiliki precision dan mean matched IoU lebih tinggi. AP objek kecil masih sangat rendah pada kedua model. Peningkatan mAP FCOS yang sebelumnya nol menunjukkan bahwa arsitektur sekarang berhasil belajar, walaupun kualitas deteksi belum cukup baik untuk semua kategori.

### 6.4. AP per kategori sebelum dan sesudah optimasi

| Kategori | Support V / T | YOLO11n AP validation awal → akhir | YOLO11n AP test awal → akhir | FCOS AP validation awal → akhir | FCOS AP test awal → akhir |
|---|---|---|---|---|---|
| Person | 831 / 869 | 0,1337 → 0,2591 | 0,1227 → 0,2630 | 0 → 0,2697 | 0 → 0,2595 |
| Book | 464 / 469 | 0,0079 → 0,0290 | 0,0024 → 0,0232 | 0 → 0,0291 | 0 → 0,0201 |
| Cell phone | 166 / 165 | 0,0206 → 0,0980 | 0,0098 → 0,0905 | 0 → 0,1380 | 0 → 0,1156 |
| TV | 177 / 180 | 0,2185 → 0,4002 | 0,2089 → 0,3709 | 0 → 0,3874 | 0 → 0,3660 |

Semua kategori mengalami peningkatan AP dibanding hasil awal. TV memiliki AP tertinggi, sementara book paling rendah. Performa object detection ponsel sudah terukur pada COCO, tetapi belum menghasilkan klasifikasi perilaku ponsel yang benar pada OEP.

### 6.5. Pemilihan confidence fitur perilaku

Setiap confidence mempunyai MLP yang dilatih secara terpisah. Seluruh perbandingan berikut berasal dari validation OEP:

| Detector | Confidence | Accuracy (%) | Macro F1 | Binary F1 | Event recall | FP menit/jam |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | 0,25 | 55,91 | 0,3220 | 0,4288 | 0,6867 | 12,34 |
| YOLO11n | 0,10 | 56,34 | 0,3085 | 0,4119 | 0,6867 | 13,40 |
| YOLO11n | **0,05** | **60,78** | **0,4157** | 0,3828 | 0,5542 | 10,64 |
| FCOS | **0,25** | 60,95 | **0,4051** | 0,4847 | 0,8193 | 12,58 |
| FCOS | 0,10 | 60,80 | 0,2740 | 0,3716 | 0,6024 | 8,52 |
| FCOS | 0,05 | 64,22 | 0,2793 | 0,3143 | 0,5663 | 6,06 |

YOLO11n memperoleh Macro F1 terbaik dengan confidence rendah 0,05 (best epoch MLP 1, total 16 epoch), sedangkan FCOS lebih baik pada 0,25 (best epoch 4, total 19 epoch). Pada FCOS, penurunan confidence menghasilkan Macro F1 lebih rendah, konsisten dengan indikasi bahwa kandidat objek ber-confidence rendah dapat mengganggu kualitas fitur. Kedua MLP terpilih mencapai best epoch sangat awal; pada epoch terakhir accuracy train masing-masing sekitar 88,91% dan 91,16% dengan loss validation meningkat, menunjukkan overfitting. Confidence dipilih khusus setiap detector berdasarkan metrik perilaku.

### 6.6. Evaluasi perilaku OEP setelah optimasi

| Detector + MLP | Split | Accuracy (%) | Macro precision | Macro recall | Macro F1 | Weighted F1 | Binary F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | Validation | 60,78 | 0,4352 | 0,4768 | 0,4157 | 0,6090 | 0,3828 |
| YOLO11n | Test | 65,29 | 0,3172 | 0,4272 | 0,3472 | 0,6606 | 0,4422 |
| FCOS | Validation | 60,95 | 0,3911 | 0,4770 | 0,4051 | 0,6311 | 0,4847 |
| FCOS | Test | 56,76 | 0,3090 | 0,4692 | 0,3432 | 0,6000 | 0,4236 |

| Detector + MLP | Split | Binary accuracy (%) | Binary precision | Binary recall | Kejadian ditemukan | Event recall | FP menit/jam |
|---|---|---:|---:|---:|---|---:|---:|
| YOLO11n | Validation | 61,89 | 0,4000 | 0,3671 | 46/83 | 0,5542 | 10,64 |
| YOLO11n | Test | 67,31 | 0,4196 | 0,4673 | 87/123 | 0,7073 | 10,75 |
| FCOS | Validation | 63,84 | 0,4479 | 0,5282 | 68/83 | 0,8193 | 12,58 |
| FCOS | Test | 59,81 | 0,3516 | 0,5327 | 91/123 | 0,7398 | 16,34 |

F1 per kelas perilaku (V / T):

| Kode | YOLO11n + MLP | FCOS + MLP |
|---|---|---|
| 0 | 0,7390 / 0,7715 | 0,7268 / 0,6943 |
| 1 | 0,2057 / 0,3817 | 0,2017 / 0,3480 |
| 2 | 0,2492 / 0,4009 | 0,4830 / 0,3688 |
| 3 | 0,4324 / 0,0485 | 0,2468 / 0,1751 |
| 5 | n/a / 0,0000 | n/a / 0,0000 |
| 6 | 0,4522 / 0,4807 | 0,3671 / 0,4732 |

Classification report pada test OEP:

| Kode | Support | Precision YOLO | Recall YOLO | F1 YOLO | Precision FCOS | Recall FCOS | F1 FCOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.586 | 0,7920 | 0,7521 | 0,7715 | 0,7837 | 0,6232 | 0,6943 |
| 1 | 316 | 0,3391 | 0,4367 | 0,3817 | 0,2792 | 0,4620 | 0,3480 |
| 2 | 1.123 | 0,4057 | 0,3963 | 0,4009 | 0,3589 | 0,3793 | 0,3688 |
| 3 | 166 | 0,0407 | 0,0602 | 0,0485 | 0,1070 | 0,4819 | 0,1751 |
| 5 | 25 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| 6 | 61 | 0,3256 | 0,9180 | 0,4807 | 0,3252 | 0,8689 | 0,4732 |

Model YOLO11n + MLP memiliki accuracy dan Macro F1 test lebih tinggi daripada FCOS + MLP. FCOS menemukan lebih banyak kejadian (91 vs 87) dengan false positive lebih besar. Kelas internet mengalami penurunan kuat dari validation ke test pada YOLO11n; deteksi objek layar tidak dapat menentukan apakah peserta sedang mengakses internet. Kode 6 memperoleh recall tinggi pada test, tetapi precision sekitar 0,325 dan definisi labelnya belum terverifikasi.

### 6.7. Perubahan terhadap baseline detection

Nilai berikut merupakan selisih hasil tahap 2 terhadap tahap 1, dari `detection_optimization_comparison.csv` (pp).

| Model | Split | Δ mAP@50 | Δ mAP@50:95 | Δ Accuracy OEP | Δ Macro F1 OEP | Δ Recall objek |
|---|---|---:|---:|---:|---:|---:|
| YOLO11n | Validation | +13,38 | +10,14 | -2,29 | +10,10 | +10,56 |
| YOLO11n | Test | +13,50 | +10,10 | -0,11 | +15,49 | +11,23 |
| FCOS | Validation | +35,82 | +20,60 | -9,31 | +24,00 | +55,98 |
| FCOS | Test | +34,51 | +19,03 | -16,30 | +20,25 | +55,44 |

YOLO11n menaikkan Macro F1 OEP test dari 0,1923 menjadi 0,3472, sementara FCOS naik dari 0,1407 menjadi 0,3432. Pada FCOS, accuracy turun ketika pipeline mulai memprediksi kelas minoritas; baseline mayoritas sebelumnya sama sekali tidak menangkap kejadian. Perubahan resolusi, jumlah data, augmentasi, optimisasi dan confidence dilakukan pada tahap yang sama, sehingga besarnya peningkatan tidak dapat dikaitkan secara terpisah pada satu perubahan.

Biaya komputasi juga meningkat: YOLO11n dari 6,314 menjadi 12,122 miliar MACs dengan latency 28,483 menjadi 40,430 ms; FCOS dari 42,235 menjadi 101,338 miliar MACs dengan latency 62,254 menjadi 122,220 ms. Benchmark tahap 1 menggunakan confidence deteksi 0,25, sementara tahap 2 menggunakan ambang kandidat 0,05. Perubahan latency mencakup pengaruh resolusi dan postprocessing baru, bukan pengukuran pengaruh resolusi secara terisolasi.

### 6.8. Kompresi detector dan MLP setelah optimasi

| Model | Varian | Accuracy OEP V / T (%) | Macro F1 OEP V / T | mAP@50 V / T | mAP@50:95 V / T |
|---|---|---|---|---|---|
| YOLO11n | FP32 | 60,78 / 65,29 | 0,4157 / 0,3472 | 0,3321 / 0,3170 | 0,1966 / 0,1869 |
| YOLO11n | FP16 storage | 60,80 / 65,30 | 0,4158 / 0,3464 | 0,3321 / 0,3171 | 0,1966 / 0,1869 |
| YOLO11n | INT8 storage | 60,85 / 65,43 | 0,3967 / 0,3502 | 0,3312 / 0,3164 | 0,1948 / 0,1870 |
| FCOS | FP32 | 60,95 / 56,76 | 0,4051 / 0,3432 | 0,3582 / 0,3451 | 0,2060 / 0,1903 |
| FCOS | FP16 storage | 61,02 / 56,70 | 0,4048 / 0,3426 | 0,3582 / 0,3451 | 0,2061 / 0,1903 |
| FCOS | INT8 storage | 61,14 / 56,21 | 0,4059 / 0,3358 | 0,3581 / 0,3460 | 0,2053 / 0,1909 |

| Model | Varian | Precision objek V / T | Recall objek V / T | Mean matched IoU V / T |
|---|---|---|---|---|
| YOLO11n | FP32 | 0,6727 / 0,6771 | 0,2949 / 0,2816 | 0,7996 / 0,8028 |
| YOLO11n | FP16 storage | 0,6727 / 0,6781 | 0,2949 / 0,2816 | 0,7996 / 0,8028 |
| YOLO11n | INT8 storage | 0,6685 / 0,6747 | 0,2955 / 0,2822 | 0,7985 / 0,8022 |
| FCOS | FP32 | 0,0967 / 0,0960 | 0,5598 / 0,5544 | 0,7492 / 0,7397 |
| FCOS | FP16 storage | 0,0966 / 0,0960 | 0,5598 / 0,5544 | 0,7492 / 0,7398 |
| FCOS | INT8 storage | 0,0966 / 0,0958 | 0,5598 / 0,5532 | 0,7486 / 0,7416 |

AP objek per kategori sebelum dan sesudah kompresi (V / T):

| Model | Varian | Person | Book | Cell phone | TV |
|---|---|---|---|---|---|
| YOLO11n | FP32 | 0,2591 / 0,2630 | 0,0290 / 0,0232 | 0,0980 / 0,0905 | 0,4002 / 0,3709 |
| YOLO11n | FP16 storage | 0,2592 / 0,2628 | 0,0290 / 0,0231 | 0,0980 / 0,0906 | 0,4003 / 0,3709 |
| YOLO11n | INT8 storage | 0,2571 / 0,2626 | 0,0284 / 0,0240 | 0,0984 / 0,0907 | 0,3952 / 0,3705 |
| FCOS | FP32 | 0,2697 / 0,2595 | 0,0291 / 0,0201 | 0,1380 / 0,1156 | 0,3874 / 0,3660 |
| FCOS | FP16 storage | 0,2698 / 0,2593 | 0,0291 / 0,0201 | 0,1380 / 0,1157 | 0,3874 / 0,3659 |
| FCOS | INT8 storage | 0,2687 / 0,2575 | 0,0286 / 0,0223 | 0,1374 / 0,1172 | 0,3865 / 0,3666 |

| Model | Varian | Weighted F1 V / T | Binary F1 V / T | Kejadian ditemukan V / T | FP menit/jam V / T |
|---|---|---|---|---|---|
| YOLO11n | FP32 | 0,6090 / 0,6606 | 0,3828 / 0,4422 | 46/83 ; 87/123 | 10,64 / 10,75 |
| YOLO11n | FP16 storage | 0,6090 / 0,6605 | 0,3830 / 0,4416 | 46/83 ; 87/123 | 10,62 / 10,73 |
| YOLO11n | INT8 storage | 0,6103 / 0,6615 | 0,3922 / 0,4394 | 47/83 ; 89/123 | 10,55 / 10,70 |
| FCOS | FP32 | 0,6311 / 0,6000 | 0,4847 / 0,4236 | 68/83 ; 91/123 | 12,58 / 16,34 |
| FCOS | FP16 storage | 0,6316 / 0,5993 | 0,4850 / 0,4225 | 68/83 ; 91/123 | 12,51 / 16,34 |
| FCOS | INT8 storage | 0,6334 / 0,5948 | 0,4969 / 0,4172 | 67/83 ; 95/123 | 12,77 / 16,55 |

F1-score setiap kelas perilaku pada test OEP setelah kompresi:

| Model | Varian | Kode 0 | Kode 1 | Kode 2 | Kode 3 | Kode 5 | Kode 6 |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO11n | FP32 | 0,7715 | 0,3817 | 0,4009 | 0,0485 | 0,0000 | 0,4807 |
| YOLO11n | FP16 storage | 0,7716 | 0,3773 | 0,4016 | 0,0490 | 0,0000 | 0,4786 |
| YOLO11n | INT8 storage | 0,7717 | 0,3800 | 0,4046 | 0,0537 | 0,0000 | 0,4912 |
| FCOS | FP32 | 0,6943 | 0,3480 | 0,3688 | 0,1751 | 0,0000 | 0,4732 |
| FCOS | FP16 storage | 0,6939 | 0,3473 | 0,3669 | 0,1743 | 0,0000 | 0,4732 |
| FCOS | INT8 storage | 0,6899 | 0,3221 | 0,3661 | 0,1714 | 0,0000 | 0,4655 |

| Model | Varian | Parameter | MACs (miliar) | MiB | Reduksi ukuran | Latency p50 / p95 (ms) | Speedup |
|---|---|---:|---:|---:|---:|---|---:|
| YOLO11n | FP32 | 2.613.026 | 12,122 | 10,177 | 0% | 40,430 / 46,143 | 1,000× |
| YOLO11n | FP16 storage | 2.613.026 | 12,122 | 5,164 | 49,26% | 39,630 / 49,397 | 1,020× |
| YOLO11n | INT8 storage | 2.613.026 | 12,122 | 2,748 | 72,99% | 39,047 / 42,284 | 1,035× |
| FCOS | FP32 | 13.245.007 | 101,338 | 50,620 | 0% | 122,220 / 126,608 | 1,000× |
| FCOS | FP16 storage | 13.245.007 | 101,338 | 25,340 | 49,94% | 121,267 / 124,166 | 1,008× |
| FCOS | INT8 storage | 13.245.007 | 101,338 | 12,767 | 74,78% | 121,626 / 125,438 | 1,005× |

| Model | Kompresi | Δ Accuracy V / T (pp) | Δ Macro F1 V / T (pp) | Δ mAP@50:95 V / T (pp) |
|---|---|---|---|---|
| YOLO11n | FP16 storage | +0,024 / +0,016 | +0,015 / -0,087 | +0,003 / -0,004 |
| YOLO11n | INT8 storage | +0,072 / +0,143 | -1,897 / +0,297 | -0,179 / +0,005 |
| FCOS | FP16 storage | +0,072 / -0,064 | -0,029 / -0,063 | +0,003 / -0,003 |
| FCOS | INT8 storage | +0,193 / -0,558 | +0,080 / -0,739 | -0,073 / +0,061 |

FP16 storage mendekati kualitas FP32 dan mengurangi ukuran sekitar setengahnya. INT8 storage mengurangi ukuran hampir tiga perempat; YOLO11n INT8 kehilangan 1,90 pp Macro F1 validation tetapi sedikit meningkat pada test. Perubahan mAP relatif kecil. Latency seluruh varian storage mendekati acuan; karena bobot dimuat kembali ke FP32, variasi ini tidak membuktikan percepatan inferensi FP16/INT8 native.

Notebook menampilkan bounding box, label objek dan confidence pada webcam/wearcam serta kelas perilaku untuk timestamp test yang sama sebelum dan sesudah kompresi (bagian 11). Ground truth yang tersedia pada OEP hanya anotasi perilaku per interval waktu. Bounding box yang terlihat di contoh adalah prediksi detector, sehingga mAP COCO tidak boleh dianggap sebagai mAP video ujian OEP.

## 7. Perbandingan kedua pendekatan dan kandidat deployment

### 7.1. Enam arsitektur utama

Untuk ringkasan lintas pendekatan, arsitektur Standard memakai konfigurasi terpilih tahap 2; ExamWatch, Temporal dan ResNet18 memakai hasil utama tahap 1; YOLO11n dan FCOS memakai hasil tahap 2. Semua baris FP32 dan dievaluasi pada split OEP yang sama. Latency classification menggunakan benchmark awal `model_comparison.csv`, sedangkan detection menggunakan benchmark pipeline lengkap relatif terhadap delapan frame input sebagaimana dijelaskan pada bagian 4.

| Model | Accuracy V / T (%) | Macro F1 V / T | Binary F1 V / T | Event recall test | Parameter | MACs (juta) | MiB | Latency (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Standard RGB + Sobel | 75,72 / 72,96 | 0,4892 / 0,3621 | 0,4598 / 0,5185 | 0,6016 | 455.910 | 211,08 | 1,800 | 0,455 |
| ExamWatch CNN | 70,13 / 64,81 | 0,4221 / 0,3189 | 0,4390 / 0,4588 | 0,6504 | 402.358 | 47,11 | 1,841 | 1,920 |
| Temporal CNN | 69,14 / 58,16 | 0,4407 / 0,2818 | 0,5436 / 0,4946 | 0,8211 | 467.894 | 141,34 | 2,092 | 1,904 |
| ResNet18 | 67,50 / 64,33 | 0,4137 / 0,3439 | 0,5122 / 0,4663 | 0,5935 | 11.314.758 | 2.135,79 | 43,381 | 3,485 |
| YOLO11n + MLP | 60,78 / 65,29 | 0,4157 / 0,3472 | 0,3828 / 0,4422 | 0,7073 | 2.613.026 | 12.122,48 | 10,177 | 40,430 |
| FCOS + MLP | 60,95 / 56,76 | 0,4051 / 0,3432 | 0,4847 / 0,4236 | 0,7398 | 13.245.007 | 101.337,75 | 50,620 | 122,220 |
| Majority baseline (kelas 0) | 70,25 / 73,06 | 0,1651 / 0,1407 | 0 / 0 | 0 | n/a | n/a | n/a | n/a |

Majority baseline mendapat accuracy test 73,06% hanya dengan memprediksi kelas 0. Model-model yang memperoleh Macro F1 dan event recall lebih tinggi sudah memberikan informasi mengenai kelas minoritas walaupun accuracy beberapa di antaranya di bawah baseline. Untuk memilih model, Macro F1 dipertimbangkan bersama cakupan kejadian, false positive dan kebutuhan komputasi.

Standard RGB + Sobel memiliki Macro F1 validation tertinggi di antara enam arsitektur utama. Dibanding YOLO11n + MLP terpilih, selisih Macro F1 validation sekitar 7,35 pp dan test 1,49 pp, dengan parameter serta ukuran model jauh lebih kecil. YOLO11n menangkap lebih banyak kejadian test (87 dibanding 74), tetapi membutuhkan tinjauan false positive 10,75 dibanding 6,22 menit/jam. FCOS unggul dalam mAP COCO dan event recall validation di antara kedua detector, sedangkan YOLO11n unggul pada Macro F1 perilaku validation serta efisiensi pipeline.

Perlu dicatat bahwa Standard baseline RGB + Sobel + Motion yang dilatih ulang tahap 2 mencapai Macro F1 test 0,3912, nilai test tertinggi di antara konfigurasi training tahap 2 classification. RGB + Sobel tetap menjadi konfigurasi terpilih dengan aturan validation. Hasil test tersebut tidak digunakan untuk mengubah pemilihan model yang telah dilakukan.

### 7.2. Kandidat deployment berdasarkan kebutuhan

| Kebutuhan | Kandidat | Bukti dan trade-off |
|---|---|---|
| Acuan classification | Standard RGB + Sobel FP32 | Macro F1 0,4892 / 0,3621, ukuran 1,800 MiB. |
| Classification GPU dengan perubahan kualitas minimal | Standard RGB + Sobel FP16 | Ukuran 0,926 MiB, latency 0,610 ms, Macro F1 test 0,3623, ukuran berkurang 48,58%. |
| Classification CPU dengan penyimpanan minimal | Standard RGB + Sobel ONNX INT8 | 0,460 MiB, Macro F1 test 0,3607, accuracy test 73,92%; lebih lambat dari ONNX FP32 pada CPU host. |
| Classification dengan parameter lebih sedikit dan cakupan kejadian | Standard compact student | 114.806 parameter, 0,497 MiB, latency 0,456 ms, menemukan 95/123 kejadian test; Macro F1 test turun ke 0,3150. |
| Detector dengan bounding box untuk tinjauan | YOLO11n + MLP FP32 / FP16 storage | YOLO11n terpilih berdasarkan Macro F1 validation; FP16 storage 5,164 MiB mempertahankan hasil hampir identik. |
| Detector dengan penyimpanan minimal | YOLO11n + MLP INT8 storage | 2,748 MiB, Macro F1 test 0,3502, 89/123 kejadian test; inferensi tetap FP32. |
| Pembanding sensitivitas deteksi objek | FCOS + MLP | Recall objek test 0,5544 dan event recall test 0,7398, tetapi precision objek 0,0960 dan biaya pipeline lebih tinggi. |

FP16 classification dan YOLO11n FP16 storage merupakan pilihan kompresi konservatif untuk mempertahankan model acuan masing-masing. INT8 classification layak diuji sebagai alternatif pada CPU embedded; pengurangan ukuran tidak menjamin latency lebih rendah. Compact student unggul tipis pada ranking validation dan menawarkan pengurangan komputasi nyata, tetapi generalisasi multiclass lebih lemah. Penetapan model final untuk perangkat tertentu masih membutuhkan benchmark dengan decoding video, preprocessing, inferensi, postprocessing, konsumsi memori, daya dan runtime perangkat yang nyata.

## 8. Cara menjalankan dan artefak

### EDA lokal

Siapkan FFmpeg dan FFprobe di PATH serta library notebook:

```bash
python -m pip install -r requirements.txt
python -m pip install pandas
```

Letakkan 24 folder `subject1` sampai `subject24` di `dataset/`. Buka `examwatch_lite_eda.ipynb` dari root proyek dan jalankan seluruh sel. Output ekstraksi menggunakan `output/dual_view_eda/`.

### Training di Kaggle

1. Impor `examwatch_lite.ipynb` untuk CNN atau `examwatch_lite_detection.ipynb` untuk YOLO.
2. Tambahkan `raajanwankhade/oep-dataset` dan `awsaf49/coco-2017-dataset` melalui **Add Input**. OEP tidak memerlukan anotasi bounding box.
3. Aktifkan GPU Accelerator dan internet, lalu pilih **Save Version > Save & Run All**.

Kedua notebook dapat dijalankan secara terpisah. Hasil akhirnya, `hasil_cnn.csv` dan `hasil_yolo.csv`, memakai kolom yang sama sehingga dapat langsung digabung.

Untuk meninjau eksperimen tahap 1, gunakan notebook hasil eksekusi tanpa suffix `-2` pada bagian 1. Untuk tahap 2, gunakan kedua notebook `-2.ipynb`, yang menyertakan output sel.

### Mengunduh hasil Kaggle

Selain melalui tab Output pada tautan di bagian 1, artefak dapat diunduh menggunakan [Kaggle CLI](https://github.com/Kaggle/kaggle-api) setelah autentikasi akun Kaggle:

```bash
python -m pip install kaggle
kaggle kernels output deanfebrio/examwatch-lite -p "kaggle results/classification_4"
kaggle kernels output deanfebrio/examwatch-lite-detection -p "kaggle results/detection_4"
```

Perintah tersebut mengunduh output versi terbaru pada saat dijalankan. Gunakan notebook dan versi Kaggle yang tercatat di bagian 1 untuk merujuk angka dalam README ini. Direktori `kaggle results/` bersifat lokal dan diabaikan Git; unduhan hasil dapat berukuran besar karena mencakup frame video dan artefak training. Periksa kelengkapan file yang dibutuhkan sebelum menggunakannya untuk inferensi atau analisis.

### Struktur output

Classification (`/kaggle/working/output/`):

```text
output/
├── frames/subject1/webcam/
├── frames/subject1/wearcam/
├── features/
├── data/
│   ├── manifest.csv
│   ├── splits.json
│   ├── class_mapping.json
│   ├── videos.csv
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   └── int8_calibration.csv
├── models/
│   └── ablation_rgb_sobel/
│       ├── best.pt
│       ├── last.pt
│       ├── model_fp32.ts
│       ├── config.json
│       ├── history.csv
│       ├── training_summary.csv
│       └── learning_curves.png
├── compression/
│   └── ablation_rgb_sobel/
│       ├── fp32.ts
│       ├── fp16.ts
│       ├── fp32.onnx
│       ├── int8.onnx
│       ├── runtime.json
│       ├── compression_metrics.csv
│       ├── fp32/
│       ├── fp16/
│       ├── onnx_fp32/
│       ├── int8/
│       └── student/
│           ├── model_fp32.ts
│           └── exported/
└── evaluation/
    ├── model_comparison.csv
    ├── ablation.csv
    ├── augmentation_comparison.csv
    ├── balancing_comparison.csv
    ├── majority_baseline.csv
    ├── selected_model.json
    ├── validation_ranking.csv
    ├── compression_comparison.csv
    ├── compression_before_after.csv
    ├── feature_examples.png
    ├── model_comparison.png
    ├── compression_comparison.png
    ├── compression_latency.png
    └── compression_examples.png
```

Direktori `models/` berisi keenam konfigurasi classification tahap 2. Pohon di atas menampilkan subdirektori model yang terpilih. Setiap direktori evaluasi model/varian memiliki metrik, classification report, confusion matrix, prediksi dan laporan per peserta untuk validation dan test.

Detection (`/kaggle/working/detection_output/`):

```text
detection_output/
├── coco/
├── frames/subject1/webcam/
├── frames/subject1/wearcam/
├── manifest.csv
├── coco_split.csv
├── coco_boxes.json
├── object_support.csv
├── splits.json
├── videos.csv
├── behavior_config.json
├── fcos_diagnosis.csv
├── fcos_probe_bias_0.csv
├── fcos_probe_bias_1.csv
├── fcos_positive_locations_bias_0.csv
├── fcos_positive_locations_bias_1.csv
├── yolo11n/
│   ├── fp32/
│   │   ├── best.pt
│   │   ├── last.pt
│   │   ├── config.json
│   │   ├── history.csv
│   │   ├── training_summary.csv
│   │   ├── confidence_comparison.csv
│   │   ├── behavior.pt
│   │   ├── pipeline.pt
│   │   ├── pipeline_metrics.csv
│   │   ├── oep_detections.jsonl
│   │   └── oep_box_examples.png
│   ├── fp16_storage/
│   └── int8_storage/
├── fcos/
│   ├── fp32/
│   ├── fp16_storage/
│   └── int8_storage/
├── detector_comparison.csv
├── detection_optimization_comparison.csv
├── object_ap_comparison.csv
├── detection_compression.csv
├── compression_before_after.csv
├── validation_ranking.csv
├── detector_comparison.png
└── compression_before_after.png
```

Struktur `fcos/` mengikuti pola `yolo11n/`. Setiap pipeline detection menyimpan `validation_object_metrics.csv`, `test_object_metrics.csv`, AP per kategori, metrik validation/test perilaku, classification report, confusion matrix, prediksi, contoh bounding box dan artefak model. `oep_detections.jsonl` berisi koordinat, label dan confidence objek pada kedua kamera. `pipeline.pt` menyimpan detector, MLP, konfigurasi dan statistik normalisasi; `compressed.pt` menyimpan versi terkompresi dalam `fp16_storage/` atau `int8_storage/`.

### Panduan membaca artefak

| Kebutuhan analisis | Classification | Detection |
|---|---|---|
| Perbandingan utama | `evaluation/model_comparison.csv` | `detector_comparison.csv` |
| Pengaruh perubahan konfigurasi | `ablation.csv`, `augmentation_comparison.csv`, `balancing_comparison.csv` | `detection_optimization_comparison.csv`, `object_ap_comparison.csv`, `fcos_diagnosis.csv` |
| Seleksi model | `evaluation/selected_model.json`, `validation_ranking.csv` | `validation_ranking.csv`, `fp32/confidence_comparison.csv` per detector |
| Kompresi | `evaluation/compression_comparison.csv`, `compression_before_after.csv` | `detection_compression.csv`, `compression_before_after.csv` |
| Analisis kesalahan | `validation_classification_report.csv`, `test_predictions.csv`, `test_per_subject.csv` (tersedia untuk kedua split) | File perilaku yang sama, ditambah `validation_object_per_class.csv` dan `test_object_metrics.csv` (tersedia untuk kedua split) |
| Visualisasi | `feature_examples.png`, `learning_curves.png`, confusion matrix, `compression_examples.png` | Kurva training detector/MLP, confusion matrix, contoh objek COCO dan `oep_box_examples.png` |

### Kontrak input untuk deployment berikutnya

Classification terpilih menerima satu pasang webcam dan wearcam pada timestamp yang sama, ukuran 192 × 144, channel RGB/Sobel/Motion dengan Motion nol dan normalisasi `/255`. Artefak `fp32.ts` dan `student/model_fp32.ts` menerima `float32`, `fp16.ts` menerima `float16`, sedangkan `fp32.onnx` dan `int8.onnx` menerima `float32` melalui input `images`, dengan kuantisasi internal pada graf INT8. Output enam logit dipetakan menggunakan kode `[0, 1, 2, 3, 5, 6]`.

Untuk detector, gunakan konfigurasi arsitektur dan input RGB 512 × 384 dari notebook. Muat detector serta MLP, pulihkan bobot storage ke FP32 jika memakai artefak terkompresi, gunakan confidence dan mean/std yang tersimpan pada paket model, bentuk fitur 168 dimensi dari tiga timestamp serta motion, lalu petakan argmax MLP ke kode OEP. Artifact `.pt` pada detection merupakan paket state dict dan metadata; pipeline dibangun dengan fungsi pada notebook. Demo dual-view terpadu dan pengujian pada hardware embedded masih menjadi pekerjaan berikutnya.

## 9. Eksperimen terdahulu dan batasan

### 9.1. Riwayat eksperimen biner webcam-only

Sebelum dual-view multiclass, penelitian memakai classification biner webcam-only. Ringkasan hasil validation CNN utama dari [archive/results/README.md](archive/results/README.md):

| Versi | Fokus eksperimen | Accuracy validation | F1 biner validation |
|---|---|---:|---:|
| v1 | CNN awal dan augmentasi | 67,45% | 0,633 |
| v2 | Frame utuh 192 × 144, batas durasi tinjauan | 62,70% | 0,483 |
| v3 | Perubahan LR, seleksi recall dan smoothing 15 detik | 74,29% | 0,644 |
| v4 | Pembobotan per kejadian | 69,99% | 0,584 |
| v5 kontrol | Weighted BCE, seleksi accuracy dengan batas tinjauan | 72,73% | 0,612 |
| v6 motion | Input RGB + motion, smoothing 9 detik | 72,75% | 0,617 |

MobileNetV3-Small ImageNet dipakai sebagai pembanding pretrained pada beberapa run biner awal. Hasil test v1 CNN adalah accuracy 43,33% dan F1 biner 0,443. Pada run v5 dan v6, masing-masing ditemukan 58/83 kejadian validation, dengan jumlah klip turun dari 145 menjadi 75. Kontrol v6 RGB belum tersedia, sehingga perubahan tersebut belum dapat dikaitkan dengan motion saja.

| Eksperimen pembanding biner | Accuracy validation | F1 biner validation |
|---|---:|---:|
| v1 CNN, 40% skor tertinggi | 71,31% | 0,603 |
| v2 MobileNetV3-Small | 62,59% | 0,481 |
| v3 MobileNetV3-Small | 67,61% | 0,551 |
| Pilot CPU v2 CNN, satu epoch | 65,94% | 0,404 |
| Pilot CPU v2 MobileNetV3-Small, satu epoch | 70,94% | 0,491 |
| Run RGB lokal CNN (13 Desember 2026) | 72,73% | 0,612 |
| Run RGB lokal MobileNetV3-Small (13 Desember 2026) | 71,96% | 0,321 |

Run RGB lokal tersimpan pada [`output/examwatch_lite/oep_rgb_20261213_011654_958079/`](output/examwatch_lite/oep_rgb_20261213_011654_958079/). CNN menemukan 58/83 kejadian, sedangkan MobileNetV3-Small menemukan 27/83. Hasil lengkap, konfigurasi, variasi aturan threshold, status test dan kompresi biner tercatat dalam arsip. Accuracy dan F1 biner tersebut tidak langsung dibandingkan dengan accuracy dan Macro F1 enam kelas pada eksperimen dual-view.

Script [`review_video.py`](review_video.py) dan [demo Streamlit](streamlit/README.md) masih berasal dari pipeline biner webcam-only. Keduanya tidak memuat model classification enam kelas atau detector + MLP hasil terbaru. Notebook Kaggle dengan nama `examwatch-lite-kaggle.ipynb` sudah berisi eksperimen dual-view tahap 1; notebook-notebook biner v1 sampai v6 berada di [`archive/`](archive/).

### 9.2. Batasan hasil

- Distribusi kelas tidak seimbang. Kelas ponsel tidak muncul pada validation dan hanya memiliki 25 timestamp test dari satu peserta; semua model utama yang dibahas belum mengenali kelas ini secara memadai.
- Makna kode 6 belum diverifikasi. Label 0 berarti di luar interval anotasi, sehingga tidak menjamin peserta bebas kecurangan. Overlap tidak dievaluasi sebagai multilabel; model saat ini mengeluarkan satu kelas per timestamp.
- Ada 24 peserta dengan jumlah kelas dan pola perilaku berbeda. Internet dan ponsel hanya muncul pada kelompok aktor dalam EDA, sedangkan percakapan didominasi peserta ujian nyata. Ablation tahap 1 dan 2 dijalankan dengan seed 42. Hasil tahap 4 memakai tiga seed, tetapi belum memiliki confidence interval.
- Split peserta konsisten dengan eksperimen terdahulu dan digunakan berulang untuk pelaporan. Test telah dilihat pada beberapa tahap penelitian, sehingga generalisasi akhir perlu dikonfirmasi dengan peserta baru yang belum pernah digunakan untuk pengembangan.
- COCO menyediakan anotasi objek, sedangkan OEP menyediakan anotasi interval perilaku. Domain gambar COCO berbeda dari webcam/wearcam. Tidak ada bounding box ground truth OEP untuk mengukur mAP di ruang ujian; `tv` hanya proxy visual objek layar. Percakapan juga tidak selalu tampak jelas pada frame yang diambil dengan 1 FPS, dan audio belum digunakan.
- Kualitas bounding box dan kualitas perilaku berbeda. FCOS menghasilkan mAP lebih tinggi tetapi precision rendah pada confidence 0,25 serta false positive OEP lebih tinggi. Deteksi buku dan ponsel belum otomatis membuktikan terjadinya kecurangan.
- Latency dilaporkan dari host Kaggle dengan cakupan benchmark yang berbeda. Penyimpanan bobot FP16/INT8 detection masih dipulihkan ke FP32. Kompresi detector native, kinerja end-to-end, daya dan penggunaan memori pada perangkat embedded fisik belum terukur.
- Simpan dataset, frame wajah peserta, dan hasil eksperimen sensitif sesuai izin sumber data. Sistem ditujukan untuk membantu manusia meninjau indikasi perilaku dan belum cukup akurat untuk mengambil keputusan kecurangan secara otomatis.

### 9.3. Status penelitian

- [x] Eksplorasi OEP, distribusi kelas, overlap, ekstraksi dan pemeriksaan sinkronisasi dual-view.
- [x] Empat arsitektur classification dari nol, ablation awal, dan kompresi seluruh model tahap 1.
- [x] Optimasi Standard CNN: ablation, mirroring, class balancing, native input, pemilihan model dan kompresi tahap 2.
- [x] Eksperimen YOLO11n dan FCOS tahap 1, diagnosis kegagalan FCOS, optimalisasi kedua detector dan uji confidence MLP tahap 2.
- [x] Evaluasi bounding box COCO, klasifikasi perilaku OEP, kompresi serta perbandingan hasil sebelum dan sesudah.
- [x] Ringkasan hasil dan trade-off enam arsitektur utama berdasarkan eksperimen yang telah dijalankan.
- [x] CNN dua output dan YOLO26n tahap 4 dengan tiga seed, data yang sama, dan metrik yang sama.
- [ ] Pengujian pada peserta eksternal untuk menilai generalisasi, terutama kelas minoritas.
- [ ] Benchmark end-to-end dan pemilihan model final terkait perangkat deployment.
- [ ] Integrasi demo dual-view classification/detection dengan visualisasi prediksi dan hasil kompresi.

### Kesimpulan

CNN dual-view dipilih untuk mengenali perilaku mencontek. Dibanding YOLO26n + MLP, accuracy, Macro F1, dan ROC-AUC-nya lebih tinggi, alarm palsunya lebih sedikit, dan modelnya lebih kecil serta lebih cepat di GPU. YOLO26n lebih unggul untuk bounding box dan menangkap lebih banyak kejadian, tetapi dengan alarm palsu yang lebih banyak.

Kedua metode masih menghasilkan sekitar 13 sampai 16 menit alarm palsu per jam. Karena itu, sistem hanya memberi tanda agar pengawas melihat gambar dan meminta klarifikasi peserta, bukan memutuskan kecurangan secara otomatis.
