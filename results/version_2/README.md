# Hasil validasi Kaggle v2: ExamWatch-Lite

**CNN utama v2 menandai lebih sedikit video daripada v1, tetapi melewatkan lebih banyak detik beranotasi.** Pada durasi tinjauan yang sama, v1 menemukan 935 detik beranotasi dan v2 menemukan 750. Perbandingan ini memakai empat peserta validasi yang sama: 4.298 detik video, termasuk 1.384 detik di dalam interval anotasi. Arsip Kaggle v2 tidak memuat hasil test.

## Perbandingan pada validasi

| Metrik | CNN v1 dari nol | CNN v2 dari nol | MobileNetV3-Small v2, pembanding ImageNet |
|---|---:|---:|---:|
| AP gabungan, skor mentah | 0,608 | 0,434 | 0,519 |
| AP rata-rata per peserta | 0,492 | 0,468 | 0,450 |
| F1 gabungan | 0,633 | 0,483 | 0,481 |
| F1 rata-rata per peserta | 0,560 | 0,439 | 0,358 |
| Precision | 49,7% | 43,6% | 43,5% |
| Recall | 87,1% | 54,2% | 53,9% |
| Durasi video yang ditandai | 56,5% | 40,0% | 39,9% |

Pada ambang masing-masing, CNN v1 menandai 2.427 detik dan CNN v2 menandai 1.719 detik. Agar durasinya setara, kami mengambil **1.719 skor v1 tertinggi** dari CSV prediksi validasi. Pada titik itu F1 v1 menjadi **0,603**, dibanding **0,483** untuk v2. Ini perhitungan ulang pada validasi; ambang dan jendela v2 juga dipilih pada validasi. Hasil tersebut belum mengukur performa pada peserta baru atau mengisolasi penyebab penurunan.

Di antara kedua model v2, CNN utama memperoleh F1 rata-rata per peserta lebih tinggi (0,439 vs 0,358). MobileNet memperoleh AP gabungan lebih tinggi dan menandai 68 dari 83 kejadian, dibanding 65 untuk CNN. Satu kejadian dihitung tertandai bila sedikitnya satu detik dalam rentang anotasi mendapat flag. Untuk konteks, aturan tandai-semua memberi F1 gabungan 0,487 tetapi mengharuskan peninjau membuka seluruh video.

## Konfigurasi run

Kedua model memakai frame RGB utuh **192 × 144**, 1 FPS, batch 64, 4 worker, seed training dan split 42. Pembagian dilakukan per peserta: 14 train, 4 validasi, 6 test. Training berjalan di Kaggle dengan Tesla T4, PyTorch 2.11.0+cu130 dan CUDA 13.0. Augmentasi train berupa horizontal flip dan color jitter. Keduanya memakai weight decay 0,05, label smoothing 0,05, bobot kelas positif 3,045, serta warmup linear diikuti cosine decay.

| Pengaturan | `examwatch_cnn` (utama) | `mobilenet_v3_small_imagenet` (pembanding) |
|---|---:|---:|
| Bobot awal; normalisasi | Acak; skala [−1, 1] | ImageNet; mean/std ImageNet |
| Parameter; MAC per frame | 545.405; 32.974.080 | 1.518.881; 32.066.336 |
| Learning rate awal | 0,002 | 0,001 |
| Epoch maksimum / warmup / patience | 50 / 3 / 10 | 20 / 1 / 5 |
| Epoch dijalankan / terpilih | 13 / 3 | 8 / 3 |
| Jendela kausal / ambang flag | 3 detik / 0,368942 | 1 detik / 0,432857 |

Keduanya berhenti karena `patience`. Pemilihan epoch memakai AP rata-rata per peserta. Porsi video yang benar-benar ditandai pada run Kaggle ini sekitar **40%**; angka 25% di dokumentasi pipeline lain tidak dipakai untuk menafsirkan hasil ini.

## Kompresi CNN utama

| Ekspor | Ukuran berkas | Latensi median model pada CPU host | Kesamaan flag dengan acuan pada 200 frame |
|---|---:|---:|---:|
| TorchScript FP32 | 2.609.072 byte | 4,25 ms/frame | 100% |
| TorchScript FP16 | 1.498.688 byte | 64,72 ms/frame | 100% |

FP16 mengurangi ukuran berkas **42,6%**, tetapi inferensi FP16 **15,2 kali lebih lambat** pada CPU host ini (batch 1, satu thread). FP32 lebih sesuai bila prioritasnya latensi pada mesin tersebut. Kesamaan flag berlaku untuk 200 frame sampel; belum ada pengukuran di perangkat embedded.

## Berkas pendukung

| Artefak | CNN utama | Pembanding |
|---|---|---|
| Konfigurasi dan versi pustaka | [config.json](examwatch_cnn/config.json) | [config.json](mobilenet_v3_small_imagenet/config.json) |
| Riwayat dan alasan training berhenti | [CSV per epoch](examwatch_cnn/history.csv) · [status](examwatch_cnn/status.json) | [CSV per epoch](mobilenet_v3_small_imagenet/history.csv) · [status](mobilenet_v3_small_imagenet/status.json) |
| Kurva training | [Grafik CNN](examwatch_cnn/learning_curves.png) | [Grafik MobileNet](mobilenet_v3_small_imagenet/learning_curves.png) |
| Hasil validasi | [Metrik](examwatch_cnn/validation_metrics.json) · [confusion matrix](examwatch_cnn/validation_confusion_matrix.png) | [Metrik](mobilenet_v3_small_imagenet/validation_metrics.json) · [confusion matrix](mobilenet_v3_small_imagenet/validation_confusion_matrix.png) |
| Pengukuran FP32 dan FP16 | [compression.json](examwatch_cnn/compression.json) | Tidak diukur |

Sumber v2: output Kaggle `examwatch_lite/oep_v2/`. Sumber v1: `validation_metrics.json` dan `validation_predictions.csv` dalam arsip privat `examwatch_results.zip`. Folder publik ini hanya berisi laporan, konfigurasi, statistik, dan grafik.
