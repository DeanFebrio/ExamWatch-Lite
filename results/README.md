# Hasil eksperimen ExamWatch-Lite

`examwatch_cnn` adalah model utama di semua versi: CNN ringan dengan 545.405 parameter, dilatih dari bobot acak. MobileNetV3-Small memakai bobot awal ImageNet hanya sebagai pembanding sejak v2.

## Konfigurasi dan perubahan per versi

| Versi / model | Input dan augmentasi train | LR awal | Epoch maks. / warmup / patience | Epoch dijalankan / terpilih | Pemilihan checkpoint dan aturan flag |
|---|---|---:|---|---|---|
| Kaggle v1 / CNN utama | 192 × 192, padding persegi, normalisasi ImageNet, crop, flip, rotasi, color jitter dan random erasing | 0,002 | 50 / 3 / 10 | 35 / 25 | F1 gabungan validasi; satu frame, tanpa batas durasi flag |
| [Kaggle v2 / CNN utama](version_2/examwatch_cnn/config.json) | 192 × 144, frame utuh, skala [−1, 1], flip dan color jitter | 0,002 | 50 / 3 / 10 | 13 / 3 | AP rata-rata per peserta; smoothing kausal dan ambang memaksimalkan F1 rata-rata peserta positif pada batas 40% |
| [Kaggle v2 / MobileNet pembanding](version_2/mobilenet_v3_small_imagenet/config.json) | 192 × 144, frame utuh, normalisasi ImageNet, flip dan color jitter | 0,001 | 20 / 1 / 5 | 8 / 3 | Sama dengan CNN v2 |
| Kaggle v3 / CNN utama | Sama dengan CNN v2 | 0,001 | 50 / 3 / 10 | Belum dijalankan | Recall gabungan tertinggi pada maksimal 40% durasi validasi |
| Kaggle v3 / MobileNet pembanding | Sama dengan MobileNet v2 | 0,001 | 20 / 1 / 5 | Belum dijalankan | Sama dengan CNN v3 |

Kaggle v1 dan v2 memakai batch 64 dan seed 42. V2 dan v3 mempertahankan split per peserta (14 train, 4 validasi, 6 test), 1 FPS, serta ukuran input yang sama. Di v3, setiap epoch mencatat recall gabungan, recall rata-rata peserta positif, persentase video yang ditandai, jumlah detik positif yang ditemukan dan AP. Jika recall gabungan seri, pilih recall rata-rata peserta positif lebih tinggi, lalu lebih sedikit flag. Bila aturan per jendela masih seri, pakai jendela yang lebih pendek.

V3 mengubah learning rate CNN dan kriteria checkpoint sekaligus. Untuk mengukur pengaruh learning rate secara terpisah, jalankan konfigurasi v3 kedua dengan `learning_rate=0.002`, seed yang sama, dan `RUN_NAME` berbeda. Perbandingan 192 × 192 vs 192 × 144 juga perlu eksperimen terpisah dengan augmentasi, normalisasi, dan kriteria evaluasi yang sama. Periksa klip yang terlewat dan alarm palsu pada validasi sebelum mengubah preprocessing; ulangi konfigurasi terpilih dengan beberapa seed sebelum membuka test.

## Perbandingan metrik evaluasi

| Versi / model | Split dan aturan | AP mentah | AP per peserta | F1 gabungan | F1 per peserta | Precision | Recall | Video ditandai | Detik beranotasi ditemukan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kaggle v1 / CNN utama | Validasi, ambang asli | 0,608 | 0,492 | 0,633 | 0,560 | 49,7% | 87,1% | 56,5% | 1.206 / 1.384 |
| Kaggle v1 / CNN utama | Validasi, 1.719 skor tertinggi | 0,608 | 0,492 | 0,603 | — | 54,4% | 67,6% | 40,0% | 935 / 1.384 |
| Kaggle v2 / CNN utama | Validasi, ambang v2 | 0,434 | 0,468 | 0,483 | 0,439 | 43,6% | 54,2% | 40,0% | 750 / 1.384 |
| Kaggle v2 / MobileNet pembanding | Validasi, ambang v2 | 0,519 | 0,450 | 0,481 | 0,358 | 43,5% | 53,9% | 39,9% | 746 / 1.384 |
| Pilot CPU v2 / CNN utama | Validasi, satu epoch | 0,430 | 0,416 | 0,404 | 0,394 | 46,3% | 35,9% | 25,0% | 497 / 1.384 |
| Pilot CPU v2 / MobileNet pembanding | Validasi, satu epoch | 0,529 | 0,419 | 0,491 | 0,270 | 56,3% | 43,5% | 24,9% | 602 / 1.384 |
| Kaggle v1 / CNN utama | Test, ambang dari validasi | 0,374 | 0,341 | 0,443 | 0,405 | 30,4% | 81,3% | 74,0% | 1.430 / 1.759 |
| Kaggle v3 / CNN utama | Validasi, belum dijalankan | — | — | — | — | — | — | — | — |
| Kaggle v3 / MobileNet pembanding | Validasi, belum dijalankan | — | — | — | — | — | — | — | — |

Validasi Kaggle v1 dan v2 memakai empat peserta dan 4.298 detik yang sama. Baris v1 dengan 1.719 skor tertinggi menyamakan durasi tinjauan dengan CNN v2; perhitungan ulang ini hanya untuk validasi. Pada durasi itu v1 menemukan 185 detik positif lebih banyak. AP mengukur peringkat skor mentah sehingga tidak berubah ketika ambangnya diubah. Belum ada hasil test v2 atau v3.

## Artefak dan cara menambahkan hasil v3

- **Kaggle v1:** `examwatch_results.zip` pada arsip privat `kaggle results/version 1/`.
- **Kaggle v2:** [konfigurasi, CSV per epoch, grafik dan metrik](version_2/README.md). Pada CPU host, kompresi FP16 CNN memperkecil artefak dari 2,61 MB menjadi 1,50 MB. Latensi median model naik dari 4,25 ms menjadi 64,72 ms per frame. Pengujian embedded belum dilakukan.
- **Pilot CPU v2:** batch 32, tanpa warmup, satu epoch. Sumber lokal: `local_outputs/oep_cpu_pilot/`. Gunakan sebagai verifikasi pipeline, bukan pengganti hasil Kaggle.
- **Kaggle v3:** output default ada di `/kaggle/working/examwatch_lite/oep_v3/`. Ekstrak `examwatch_validation_oep_v3.zip` ke `results/version_3/`, lalu isi baris v3 di tabel ini dari `validation_metrics.json`. `examwatch_aggregate_oep_v3.zip` tersedia setelah test final dijalankan dengan `FINAL_TEST=True`. Simpan prediksi per detik, video, frame, dan bobot di luar GitHub.
