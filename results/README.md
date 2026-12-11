# Hasil eksperimen ExamWatch-Lite

`examwatch_cnn` adalah CNN ringan yang dilatih dari bobot acak. Varian RGB memiliki 545.405 parameter; varian gerak v6 memiliki 545.549. MobileNetV3-Small memakai bobot awal ImageNet hanya sebagai pembanding sejak v2.

## Konfigurasi dan perubahan per versi

**V6 gerak mencapai akurasi validasi 72,75%, hanya satu detik prediksi benar lebih banyak dari v5 kontrol (72,73%).** V6 memenuhi syarat deteksi dan tinjauan: 58/83 kejadian, recall per detik 68,28% (minimum 65%), recall rata-rata peserta 56,27% (minimum 53,62%), 39,02% durasi ditandai (maksimum 40%), dan 75 klip (maksimum 441). Dibanding v5, jumlah kejadian sama dan jumlah klip turun dari 145 ke 75, tetapi durasi yang ditandai bertambah 39 detik: 20 detik beranotasi dan 19 detik di luar anotasi. Recall `subject5` naik dari 11,19% ke 15,73%, sementara `subject11` turun dari 43,69% ke 36,89%.

Checkpoint epoch 5 memenuhi syarat pendamping, tetapi belum mencapai target akurasi 75% atau 80%. Angka diagnostik tertinggi pada epoch 13 adalah 77,83% dengan hanya 35/83 kejadian, recall per detik 55,78%, dan recall rata-rata peserta 43,77%. Aturan itu tidak memenuhi syarat seleksi.

`oep_v6_motion` memakai RGB dan satu kanal selisih intensitas dari detik sebelumnya. Pembanding `oep_v6_control` (RGB saja) belum tersedia, sehingga perubahan jumlah klip belum bisa dikaitkan dengan fitur gerak; jendela smoothing juga berubah dari 3 menjadi 9 detik. Pembanding MobileNet dinonaktifkan dan hasil test v6 belum tersedia.

Audit prediksi v5 menunjukkan `subject18` menyumbang 526 dari 713 detik alarm palsu, sedangkan `subject5` menyumbang 254 dari 459 detik positif yang terlewat. Pada ekstraksi lokal dengan detik dan label yang cocok, median perubahan intensitas seluruh frame `subject18` serupa pada detik positif yang tertangkap dan pada alarm palsu. V6 mempertahankan lokasi perubahan di kanal gerak agar CNN dapat menguji apakah pola gerak lokal membantu.

**V5 kontrol mencapai akurasi validasi 72,73%, naik 2,75 poin persentase dari v4 (69,99%) dan masih di bawah v3 resmi (74,29%) serta target 75%.** Baseline selalu negatif mencapai 67,80%; balanced accuracy v5 kontrol adalah 71,18%. V5 kontrol memenuhi seluruh syarat pendamping: 58/83 kejadian, recall per detik 66,84% (minimum 65%), recall rata-rata peserta 56,01% (minimum 53,62%), 38,11% durasi ditandai (maksimum 40%), dan 145 klip (maksimum 441). Dibanding v4, run ini menangkap jumlah kejadian yang sama dan menemukan 19 detik beranotasi lebih banyak dengan 69 klip lebih sedikit. Recall per detik masih bervariasi antar peserta, dari 11,19% pada `subject5` hingga 85,51% pada `subject18`.

Run `oep_v5_control` memakai BCE berbobot kelas tanpa pembobotan per kejadian. Hasil `oep_v5_event` belum tersedia, sehingga perubahan akurasi belum bisa dikaitkan dengan pembobotan. Pembanding MobileNet dinonaktifkan dan test belum dijalankan.

**V4 mendeteksi 58 dari 83 kejadian validasi (69,9%); target minimal 72 belum tercapai.** Acuan v3 tanpa smoothing menemukan 67 kejadian dalam 441 klip. V4 menghasilkan 214 klip, menaikkan recall rata-rata peserta dari 53,62% menjadi 57,91%, dan menandai 1.718 dari 4.298 detik (39,97%). Ketiga syarat pendamping terpenuhi, tetapi v4 melewatkan sembilan kejadian lebih banyak dari acuan. Dibanding aturan resmi v3 dengan smoothing 15 detik, v4 menemukan empat kejadian lebih banyak (58 vs 54), dengan F1 per frame lebih rendah (0,584 vs 0,644).

Run `oep_v4` menyamakan total bobot tiap kejadian positif saat training. Hasil `oep_v4_control` dengan bobot frame biasa belum tersedia, sehingga pengaruh pembobotan belum dapat dipisahkan dari perubahan aturan seleksi. Pembanding MobileNet dinonaktifkan pada run ini.

| Versi / model | Input dan augmentasi train | LR awal | Epoch maks. / warmup / patience | Epoch dijalankan / terpilih | Pemilihan checkpoint dan aturan flag |
|---|---|---:|---|---|---|
| Kaggle v1 / CNN utama | 192 × 192, padding persegi, normalisasi ImageNet, crop, flip, rotasi, color jitter dan random erasing | 0,002 | 50 / 3 / 10 | 35 / 25 | F1 gabungan validasi; satu frame, tanpa batas durasi flag |
| [Kaggle v2 / CNN utama](version_2/examwatch_cnn/config.json) | 192 × 144, frame utuh, skala [−1, 1], flip dan color jitter | 0,002 | 50 / 3 / 10 | 13 / 3 | AP rata-rata per peserta; smoothing kausal dan ambang memaksimalkan F1 rata-rata peserta positif pada batas 40% |
| [Kaggle v2 / MobileNet pembanding](version_2/mobilenet_v3_small_imagenet/config.json) | 192 × 144, frame utuh, normalisasi ImageNet, flip dan color jitter | 0,001 | 20 / 1 / 5 | 8 / 3 | Sama dengan CNN v2 |
| [Kaggle v3 / CNN utama](version_3/examwatch_cnn/config.json) | Sama dengan CNN v2 | 0,001 | 50 / 3 / 10 | [22 / 12](version_3/examwatch_cnn/status.json) | Recall gabungan tertinggi pada maksimal 40% durasi validasi; jendela 15 detik, ambang 0,209149 |
| [Kaggle v3 / MobileNet pembanding](version_3/mobilenet_v3_small_imagenet/config.json) | Sama dengan MobileNet v2 | 0,001 | 20 / 1 / 5 | [10 / 5](version_3/mobilenet_v3_small_imagenet/status.json) | Kriteria sama dengan CNN v3; jendela 15 detik, ambang 0,454332 |
| [Kaggle v4 / CNN utama](version_4/examwatch_cnn/config.json) | Sama dengan CNN v2; loss berbobot per kejadian | 0,001 | 50 / 3 / 10 | [26 / 16](version_4/examwatch_cnn/status.json) | Cakupan kejadian dengan batas durasi, klip dan recall peserta; jendela 3 detik, ambang 0,271038 |
| [Kaggle v5 / CNN kontrol](version_5/examwatch_cnn/config.json) | Sama dengan CNN v2; tanpa pembobotan per kejadian | 0,001 | 50 / 3 / 10 | [15 / 5](version_5/examwatch_cnn/status.json) | Akurasi tertinggi dengan batas deteksi dan tinjauan; jendela 3 detik, ambang 0,676320 |
| [Kaggle v6 / CNN gerak](version_6/examwatch_cnn/config.json) | 192 × 144, RGB + selisih intensitas, flip dan color jitter bersama pada pasangan frame | 0,001 | 50 / 3 / 10 | [15 / 5](version_6/examwatch_cnn/status.json) | Kriteria sama dengan CNN v5; jendela 9 detik, ambang 0,608800 |

Ketiga run Kaggle memakai batch 64 dan seed 42. V2 dan v3 mempertahankan split per peserta (14 train, 4 validasi, 6 test), 1 FPS, serta ukuran input yang sama. Di v3, setiap epoch mencatat recall gabungan, recall rata-rata peserta positif, persentase video yang ditandai, jumlah detik positif yang ditemukan dan AP. Jika recall gabungan seri, pilih recall rata-rata peserta positif lebih tinggi, lalu lebih sedikit flag. Bila aturan per jendela masih seri, pakai jendela yang lebih pendek. Kedua model v3 berhenti karena `patience`.

V3 mengubah learning rate CNN dan kriteria checkpoint sekaligus. Untuk mengukur pengaruh learning rate secara terpisah, jalankan konfigurasi v3 kedua dengan `learning_rate=0.002`, seed yang sama, dan `RUN_NAME` berbeda. Perbandingan 192 × 192 vs 192 × 144 juga perlu eksperimen terpisah dengan augmentasi, normalisasi, dan kriteria evaluasi yang sama. Periksa klip yang terlewat dan alarm palsu pada validasi sebelum mengubah preprocessing; ulangi konfigurasi terpilih dengan beberapa seed sebelum membuka test.

## Perbandingan metrik evaluasi

| Versi / model | Split dan aturan | AP mentah | AP per peserta | F1 gabungan | F1 per peserta | Precision | Recall | Video ditandai | Detik beranotasi ditemukan | Akurasi |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:| ---: |
| Kaggle v1 / CNN utama | Validasi, ambang asli | 0,608 | 0,492 | 0,633 | 0,560 | 49,7% | 87,1% | 56,5% | 1.206 / 1.384 | 67,45% |
| Kaggle v1 / CNN utama | Validasi, 1.719 skor tertinggi | 0,608 | 0,492 | 0,603 | — | 54,4% | 67,6% | 40,0% | 935 / 1.384 | 71,31% |
| Kaggle v2 / CNN utama | Validasi, ambang v2 | 0,434 | 0,468 | 0,483 | 0,439 | 43,6% | 54,2% | 40,0% | 750 / 1.384 | 62,70% |
| Kaggle v2 / MobileNet pembanding | Validasi, ambang v2 | 0,519 | 0,450 | 0,481 | 0,358 | 43,5% | 53,9% | 39,9% | 746 / 1.384 | 62,59% |
| [Kaggle v3 / CNN utama](version_3/examwatch_cnn/validation_metrics.json) | Validasi, ambang v3 | 0,564 | 0,474 | 0,644 | 0,528 | 58,1% | 72,2% | 40,0% | 999 / 1.384 | 74,29% |
| [Kaggle v3 / MobileNet pembanding](version_3/mobilenet_v3_small_imagenet/validation_metrics.json) | Validasi, ambang v3 | 0,544 | 0,405 | 0,551 | 0,334 | 49,8% | 61,8% | 40,0% | 855 / 1.384 | 67,61% |
| [Kaggle v4 / CNN utama](version_4/examwatch_cnn/validation_metrics.json) | Validasi, ambang v4 | 0,565 | 0,506 | 0,584 | 0,467 | 52,7% | 65,5% | 40,0% | 906 / 1.384 | 69,99% |
| [Kaggle v5 / CNN kontrol](version_5/examwatch_cnn/validation_metrics.json) | Validasi, ambang v5 | 0,578 | 0,491 | 0,612 | 0,505 | 56,5% | 66,8% | 38,1% | 925 / 1.384 | 72,73% |
| Kaggle v5 / CNN berbobot kejadian | Validasi, menunggu run | — | — | — | — | — | — | — | — | — |
| [Kaggle v6 / CNN gerak](version_6/examwatch_cnn/validation_metrics.json) | Validasi, ambang v6 | 0,578 | 0,493 | 0,617 | 0,513 | 56,4% | 68,3% | 39,0% | 945 / 1.384 | 72,75% |
| Kaggle v6 / CNN kontrol | Validasi, menunggu run | — | — | — | — | — | — | — | — | — |
| Pilot CPU v2 / CNN utama | Validasi, satu epoch | 0,430 | 0,416 | 0,404 | 0,394 | 46,3% | 35,9% | 25,0% | 497 / 1.384 | 65,94% |
| Pilot CPU v2 / MobileNet pembanding | Validasi, satu epoch | 0,529 | 0,419 | 0,491 | 0,270 | 56,3% | 43,5% | 24,9% | 602 / 1.384 | 70,94% |
| Kaggle v1 / CNN utama | Test, ambang dari validasi | 0,374 | 0,341 | 0,443 | 0,405 | 30,4% | 81,3% | 74,0% | 1.430 / 1.759 | 43,33% |

**Pada durasi tinjauan yang sama (1.719 dari 4.298 detik validasi), CNN v3 menemukan 999 detik beranotasi: 249 lebih banyak dari v2 dan 64 lebih banyak dari v1.** Baris v1 pada durasi tersebut dihitung ulang dari 1.719 skor tertingginya. V1 tetap memiliki AP mentah tertinggi (0,608); AP menilai urutan skor di semua ambang, sedangkan recall di sini menilai satu batas tinjauan. Hasil ketiga versi berasal dari empat peserta validasi yang sama. Belum ada hasil test v2 atau v3.

## Artefak eksperimen

- **EDA:** bagian 3b notebook menulis tabel dan grafik EDA agregat ke `<RUN_NAME>/eda/`. Belum ada hasil EDA dari data asli; hasilnya menunggu run Kaggle berikutnya. Setelah ditinjau, berkas agregat (CSV/PNG, tanpa frame) boleh disalin ke `results/eda/`.

- **Kaggle v6 gerak:** [hasil validasi CNN](version_6/examwatch_cnn/validation_metrics.json), [riwayat per epoch](version_6/examwatch_cnn/history.csv), dan [uji kompresi](version_6/examwatch_cnn/compression.json) berasal dari arsip privat `kaggle results/version 6/examwatch_lite/oep_v6_motion/examwatch_validation_oep_v6_motion.zip`. Pada CPU host, FP16 memperkecil berkas dari 2,61 menjadi 1,50 MB, sementara latensi median model naik dari 4,74 menjadi 67,03 ms/frame. Flag kedua ekspor cocok dengan acuan pada 200 frame sampel. Perangkat embedded belum diuji.
- **Kaggle v5 kontrol:** [hasil validasi CNN](version_5/examwatch_cnn/validation_metrics.json), [riwayat per epoch](version_5/examwatch_cnn/history.csv), dan [uji kompresi](version_5/examwatch_cnn/compression.json) berasal dari arsip privat `kaggle results/version 5/examwatch_lite/oep_v5_control/examwatch_validation_oep_v5_control.zip`. Pada CPU host, FP16 memperkecil berkas dari 2,61 menjadi 1,50 MB, tetapi latensi median naik dari 5,05 menjadi 69,50 ms/frame. Flag kedua ekspor cocok dengan acuan pada 200 frame sampel. Perangkat embedded belum diuji.
- **Kaggle v4:** [hasil validasi CNN](version_4/examwatch_cnn/validation_metrics.json), [riwayat per epoch](version_4/examwatch_cnn/history.csv), dan [uji kompresi](version_4/examwatch_cnn/compression.json). Pada CPU host, FP16 memperkecil berkas dari 2,61 menjadi 1,50 MB, tetapi latensi naik dari 4,31 menjadi 66,10 ms/frame. Flag kedua ekspor cocok dengan acuan pada 200 frame sampel. Belum tersedia hasil test v4 atau pengukuran embedded.

- **Kaggle v1:** `examwatch_results.zip` pada arsip privat `kaggle results/version 1/`.
- **Kaggle v2:** [konfigurasi, CSV per epoch, grafik dan metrik](version_2/README.md). Pada CPU host, kompresi FP16 CNN memperkecil artefak dari 2,61 MB menjadi 1,50 MB. Latensi median model naik dari 4,25 ms menjadi 64,72 ms per frame. Pengujian embedded belum dilakukan.
- **Pilot CPU v2:** batch 32, tanpa warmup, satu epoch. Sumber lokal: `local_outputs/oep_cpu_pilot/`. Gunakan sebagai verifikasi pipeline, bukan pengganti hasil Kaggle.
- **Kaggle v3:** [artefak validasi](version_3/) dari `examwatch_validation_oep_v3.zip`, termasuk [riwayat CNN](version_3/examwatch_cnn/history.csv) dan [riwayat MobileNet](version_3/mobilenet_v3_small_imagenet/history.csv). Pada [uji kompresi CNN](version_3/examwatch_cnn/compression.json), FP16 mengecilkan artefak dari 2,61 MB menjadi 1,50 MB. Latensi median model pada CPU host naik dari 4,34 menjadi 64,90 ms/frame. Kedua ekspor menghasilkan flag yang sama dengan acuan pada 200 frame sampel. Perangkat embedded belum diuji.
