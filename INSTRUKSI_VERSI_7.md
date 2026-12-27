# Instruksi lanjutan ExamWatch-Lite: versi 7

Dokumen ini adalah serah terima dari percakapan sebelumnya. Baca seluruhnya sebelum bekerja. Jawab dalam bahasa Indonesia yang singkat dan mudah dipahami.

**Tugas utama:** tingkatkan hasil model **non-pretrained** (CNN murni dan YOLO26n dari bobot acak). Versi 6 (pretrained) tetap dipakai, tetapi hanya sebagai pembanding.

## 1. Tujuan proyek

Mendeteksi indikasi mencontek dari **satu gambar webcam dan satu gambar wearcam** pada detik yang sama. Dosen meminta perbandingan yang setara antara CNN biasa dan YOLO. Keduanya harus memiliki dua output:

| Output | Data | Metrik utama |
|---|---|---|
| Klasifikasi 6 perilaku (kode 0, 1, 2, 3, 5, 6) | MSU OEP | Accuracy, Macro F1, event recall |
| Bounding box 4 objek (person, book, cell phone, tv) | COCO | mAP@50 |

## 2. Aturan yang wajib diikuti

**Model**
- CNN utama harus **CNN murni**: arsitektur buatan sendiri, dilatih dari bobot acak. MobileNet, ResNet, dan arsitektur jadi lainnya **tidak boleh** menjadi CNN utama.
- Perubahan arsitektur, bobot awal, atau sumber pengetahuan dari model lain harus **ditanyakan secara terpisah dan jelas** kepada pengguna sebelum dikerjakan. Pada versi 6 hal ini tidak dilakukan dengan benar.
- Input hanya gambar. Tidak ada audio, penggabungan antardetik, atau pemotongan wajah.
- CNN dan YOLO tidak digabung, karena keduanya sedang dibandingkan.
- Model harus tetap ringan (saat ini sekitar 2–2,6 juta parameter).
- Pengguna lebih memilih menegur daripada melewatkan orang yang mencontek. Accuracy yang diharapkan 70–80%.

**Notebook dan data**
- Tetap dua notebook: `examwatch_lite.ipynb` (CNN) dan `examwatch_lite_detection.ipynb` (YOLO). Semua langkah berada di dalamnya, dan semua sel harus jalan di Kaggle tanpa flag atau batas epoch untuk percobaan.
- Kode rapi seperti contoh Keras: fungsi pendek, satu langkah per baris, metrik dari library, markdown bahasa Indonesia.
- Label dataset, EDA, dan pembagian peserta tidak diubah.
- Rancangan dipilih dari data **validation**. Data test hanya untuk laporan akhir.

**Git, Kaggle, dan privasi**
- Bekerja langsung di `main`, jangan membuat branch baru. Commit dan push hanya jika diminta. Jangan push `docs/`.
- Repo GitHub bersifat publik, dan notebook hasil memuat wajah peserta. Ingatkan pengguna sebelum push. Kedua kernel Kaggle harus tetap privat.
- Jangan menjalankan training panjang di laptop: tidak ada GPU dan RAM terbatas.

## 3. Yang sudah dikerjakan

Semua angka berasal dari data test. Versi 1 dan 2 memakai satu seed, versi 3 sampai 6 memakai rata-rata tiga seed.

| Versi | CNN | Acc | Macro F1 | mAP@50 | YOLO | Acc | Macro F1 | mAP@50 |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1 | CNN biasa, RGB + Sobel + Motion | 72,6% | 0,348 | - | YOLO11n + MLP | 65,4% | 0,192 | 0,182 |
| 2 | RGB + Sobel | 73,0% | 0,362 | - | COCO dan resolusi ditambah | 65,3% | 0,347 | 0,317 |
| 3 | CNN dua output | 68,4% | 0,355 | gagal | YOLO26n + MLP | 64,3% | 0,314 | 0,341 |
| **4** | **CNN murni, COCO lalu OEP + COCO** | **71,8%** | **0,395** | **0,222** | YOLO26n + MLP, data dan metrik disamakan | 61,3% | 0,291 | 0,368 |
| 5 | Uji attention, tidak terpilih | 72,0% | 0,382 | 0,216 | Uji attention, tidak terpilih | 62,0% | 0,279 | 0,368 |
| 6 | MobileNetV2 + ImageNet (**pembanding**) | 78,8% | 0,514 | 0,352 | YOLO26n + ImageNet, seluruh model belajar OEP (**pembanding**) | 79,1% | 0,572 | 0,463 |

- Baseline accuracy test: **73,1%**, yaitu model yang selalu menjawab "tidak mencontek".
- mAP@50 versi 1–3 memakai gambar uji COCO yang berbeda, sehingga tidak dapat dibandingkan langsung dengan versi 4–6.
- **Acuan non-pretrained saat ini adalah versi 4.**

**Sudah dicoba dan tidak membantu, jangan diulang tanpa alasan baru:**

| Percobaan | Hasil |
|---|---|
| Attention + label smoothing 0,1 | Macro F1 validation turun: CNN 0,541 ke 0,488, YOLO 0,373 ke 0,333 |
| Membalik gambar OEP kiri-kanan | Macro F1 validation turun 0,489 ke 0,371 |
| Balanced sampling | Kejadian yang tertangkap naik, tetapi Macro F1 turun dan alarm palsu bertambah |
| Motion (selisih antardetik) | Tidak konsisten, dan bukan input satu gambar |
| Satu bounding box per gambar (versi 3) | mAP mendekati nol. Gunakan tebakan per sel |

## 4. Pandangan baru dari versi 6

**a. Masalahnya bukan ukuran model.** Komputasi CNN versi 4 dan versi 6 hampir sama (2,76 dan 2,66 miliar MAC), dan parameternya mirip (2,0 dan 2,6 juta). Hasilnya jauh berbeda. Penyebab yang mungkin adalah kedalaman arsitektur dan pengetahuan visual awal. Encoder versi 4 hanya memiliki 5 lapisan konvolusi, sedangkan MobileNetV2 sekitar 50.

**b. CNN murni belum cukup belajar pada tahap 1.** Setelah 50 epoch COCO, loss versi 4 masih 1,96 dengan mAP@50 validation 0,19. Versi 6 mencapai loss 1,00 dan mAP@50 0,32. Tahap 1 hanya memakai 5.400 dari sekitar 118.000 gambar train COCO.

**c. YOLO versi 4 dan 5 dirugikan oleh cara training.** Backbone-nya dibekukan setelah COCO, dan hanya classifier kecil yang belajar dari OEP. CNN dilatih seluruhnya. Versi 6 sudah memperbaikinya.

**d. Kenaikan versi 6 merata, bukan hanya pada kelas 0.** Recall test, gabungan tiga seed:

| Kelas | CNN v4 | CNN v6 | YOLO v4 | YOLO v6 |
|---|---:|---:|---:|---:|
| 0 Luar anotasi | 0,862 | 0,919 | 0,755 | 0,913 |
| 1 Buku/catatan | 0,446 | 0,544 | 0,237 | 0,661 |
| 2 Percakapan | 0,271 | 0,412 | 0,260 | 0,390 |
| 3 Internet | 0,645 | 0,880 | 0,313 | 0,705 |
| 5 Ponsel (25 detik) | 0,000 | 0,000 | 0,000 | 0,400 |
| 6 Belum terverifikasi | 0,656 | 0,852 | 0,475 | 0,885 |

**e. Percakapan memiliki batas alami.** Model pretrained pun hanya mengenali sekitar 40%, karena suara tidak dipakai. Jangan menjanjikan kenaikan besar di kelas ini.

**f. Versi 4 dan 6 bukan uji pretrained yang bersih.** Pada CNN, arsitektur dan bobot awal berubah bersamaan. Pada YOLO, bobot awal, cara training, ukuran input, dan input classifier berubah bersamaan. Jangan menulis bahwa seluruh kenaikan berasal dari ImageNet.

## 5. Usulan versi 7

Urutan berikut disusun dari yang paling jelas manfaatnya. Penyebab pada bagian 4 masih dugaan sampai diuji.

| No | Usulan | Berlaku untuk | Dasar | Perlu izin? |
|---:|---|---|---|---|
| 1 | Latih YOLO26n dari **bobot acak** dengan cara training versi 6 | YOLO | 4c | Tidak, tetap non-pretrained |
| 2 | **Perdalam CNN murni** dengan blok residual buatan sendiri, komputasi dijaga sekitar 2,7 miliar MAC | CNN | 4a | Ya, tunjukkan rancangan blok ke pengguna dulu |
| 3 | **Perbanyak data tahap 1:** lebih banyak gambar COCO, dan bila mungkin seluruh 80 kategori | CNN dan YOLO | 4b | Ya, waktu GPU bertambah |
| 4 | Latih tahap 1 lebih lama, karena CNN versi 4 masih membaik di akhir | CNN dan YOLO | 4b | Tidak |
| 5 | *Knowledge distillation* dari model versi 6 | CNN dan YOLO | 4a, 4b | **Ya, tanyakan dosen.** Pengetahuan pretrained masuk secara tidak langsung |

**Catatan pelaksanaan**
- **Nomor 1 dikerjakan lebih dulu.** Pada kode YOLO versi 6, hapus `.load("yolo26n-cls.pt")` dan pastikan `pretrained=False`. Karena hanya bobot awal yang berubah, hasilnya menjadi **perbandingan bersih pretrained dan non-pretrained** terhadap versi 6.
- **Nomor 2:** kode awal CNN murni ada di `examwatch-lite-kaggle-4.ipynb`. Pertahankan tebakan bounding box per sel 36 × 48. Bandingkan rancangan lama dan baru dengan satu seed pada validation, lalu latih pemenangnya dengan tiga seed.
- **Nomor 3:** gambar tidak akan muat di RAM Kaggle jika semuanya disimpan sebagai array, jadi baca dari disk. Gambar validation dan test COCO tidak boleh ikut training. Jumlah gambar harus sama untuk CNN dan YOLO.
- Ubah satu hal pada satu waktu supaya pengaruhnya dapat dijelaskan ke dosen.
- **Opsional:** MobileNetV2 dari bobot acak sebagai pembanding, untuk memisahkan pengaruh arsitektur dan ImageNet. Ini bukan CNN utama.
- Data test sudah dilihat pada banyak versi. Jangan memakainya untuk memilih rancangan.

**Tabel akhir yang dituju**

| | Non-pretrained (utama) | Pretrained (pembanding) |
|---|---|---|
| CNN | CNN murni versi 7, atau versi 4 jika tidak membaik | MobileNetV2 versi 6 |
| YOLO26n | Versi 7, seluruh model belajar OEP | Versi 6 |

Tidak ada jaminan model non-pretrained mencapai 78–79%. Target pertama yang wajar: melewati versi 4 dan baseline 73,1%.

## 6. Kondisi terakhir (27 Desember 2026)

**Git:** semua pekerjaan sampai versi 6 dan dokumen ini sudah ada di GitHub `main`. Versi 7 dimulai dari commit terakhir tersebut. Hanya `docs/` yang sengaja tidak di-push.

**Perlu dirapikan:**
- `examwatch_lite.ipynb` masih berisi MobileNetV2. Ganti dengan CNN murni.
- README masih menampilkan versi 6 sebagai "Hasil terbaru". Ubah menjadi dua bagian: hasil utama non-pretrained dan pembanding pretrained.

**Kaggle:** kernel `deanfebrio/examwatch-lite` (terakhir versi 37) dan `deanfebrio/examwatch-lite-detection` (terakhir versi 11). Sisa kuota GPU 6,37 jam, diperbarui 2 Januari 2027. Kedua run versi 6 menghabiskan sekitar 8,8 jam (kuota terpakai naik dari 14,84 menjadi 23,63 jam), jadi **ukur waktu per epoch dan cek kuota sebelum mengirim**. Maksimal dua sesi GPU sekaligus, dan antrean dapat lebih dari satu jam.

**File penting**

| Lokasi | Isi |
|---|---|
| `examwatch-lite-kaggle-4.ipynb` | CNN murni terbaik, sudah dijalankan |
| `examwatch-lite-kaggle-6.ipynb`, `examwatch-lite-detection-kaggle-6.ipynb` | Pembanding pretrained |
| `kaggle results/classification_*`, `kaggle results/detection_*` | Bobot, prediksi, dan riwayat training (tidak masuk Git) |
| `kaggle results/alat/` | Skrip bantu (tidak masuk Git) |

**Skrip di `kaggle results/alat/`**
- `v8/build.py`: membuat kedua notebook versi 6.
- `v8/smoke.py cnn|yolo`: menjalankan semua sel dengan data kecil di CPU.
- `v8/learn.py cnn|yolo 130`: memeriksa apakah model bisa belajar kelas dan kotak.
- `v3/push.py <folder alat> <notebook> <kernel> x 0`: mengirim ke Kaggle sebagai kernel privat dengan GPU T4.
- `v4/getnb.py <kernel> <versi> <file>`: mengunduh notebook yang sudah dijalankan. `v8/show.py <file>` menampilkan hasilnya.

Uji di laptop membutuhkan environment Python terpisah dengan `torch`, `torchvision`, `ultralytics==8.4.257`, `onnxruntime`, dan `torchmetrics`. Environment lama berada di folder sementara dan mungkin sudah terhapus.

## 7. Langkah pertama di percakapan baru

1. Baca dokumen ini, lalu cek `git status` dan kuota Kaggle.
2. Tunjukkan rancangan CNN murni yang baru dan perkiraan waktu GPU. Minta persetujuan pengguna.
3. Setelah disetujui, kerjakan nomor 1 dan 2, uji di laptop dengan data kecil, lalu jalankan di Kaggle.
4. Bandingkan dengan versi 4 dan versi 6 secara jujur, termasuk jika hasilnya lebih buruk.
