# ExamWatch-Lite

## 1. Introduction

ExamWatch-Lite menguji apakah CNN ringan yang dilatih **dari nol** dapat menandai detik-detik video webcam ujian online yang berada di dalam interval perilaku beranotasi pada **MSU Online Exam Proctoring (OEP)**. Skor model dipakai untuk menandai cuplikan yang perlu ditinjau manusia. Satu frame tidak cukup untuk memastikan seseorang curang.

Aturan model:

- **Model utama `examwatch_cnn`** dirancang sendiri dan dilatih dari bobot acak, tanpa bobot pralatih.
- **Model pralatih hanya pembanding.** MobileNetV3-Small dengan bobot ImageNet dilatih dan dievaluasi dengan protokol yang sama, lalu hasilnya ditampilkan berdampingan dengan model utama.

## 2. About the Dataset

Bagian eksplorasi di [`examwatch_lite.ipynb`](examwatch_lite.ipynb) menampilkan durasi video, pembagian peserta, dan garis waktu label. Aktifkan `SHOW_WEBCAM_EXAMPLES` untuk melihat tiga pasangan cuplikan dan frame di dalam serta di luar anotasi.

**Sumber:** [MSU Online Exam Proctoring Dataset, Kaggle](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset). Pembuatnya Yousef Atoum, Liping Chen, Alex X. Liu, Stephen D. H. Hsu, dan Xiaoming Liu (*Automated Online Exam Proctoring*, IEEE Transactions on Multimedia).

- Menurut `READ_ME.txt` dataset, ada 24 mahasiswa MSU:
  - **15 aktor** (`subject1`–`subject9`, `subject17`, `subject20`–`subject24`) memerankan kecurangan tanpa instruksi khusus.
  - **9 peserta ujian nyata** (`subject10`–`subject16`, `subject18`, `subject19`) perilakunya dipancing oleh pengawas, misalnya dengan diajak bicara, didatangi, atau diberi buku.
- Setiap folder berisi `gt.txt`, audio `.wav`, video webcam `<username>1.avi`, dan video wearcam `<username>2.avi`. Proyek ini hanya memakai webcam dan `gt.txt`.
- Setiap baris `gt.txt` berisi `MMSS MMSS kode`, yaitu waktu mulai, waktu selesai, dan jenis perilaku. Notebook merujuk paper asli OEP untuk arti kode 1–5; arti kode 6 pada data lokal belum terverifikasi.
  - Pada data lokal yang diperiksa, jumlah interval per kode adalah: kode 1: 192, kode 2: 285, kode 3: 52, kode 5: 15, kode 6: 21.
  - Label `1` berarti detik itu berada di dalam interval `[mulai, selesai)` mana pun; label `0` berarti di luar anotasi.
  - Kode perilaku tetap disimpan di manifest untuk analisis per kode.
- Ekstraksi lokal sebelumnya menghasilkan **25.136 frame**: 6.726 berlabel `1` dan 18.410 berlabel `0`. Ini statistik data, bukan hasil training.
- Pembagian dilakukan per peserta dengan `split_seed = 42`, dan proporsi aktor serta ujian nyata dijaga. Frame satu peserta tidak pernah muncul di dua split.

  | Split | Peserta | Frame | Positif | F1 baseline "tandai semua" |
  |---|---|---:|---:|---:|
  | Train | 9 aktor + 5 ujian nyata | 14.493 | 24,7% | – |
  | Validation | subject4, 5, 11, 18 | 4.298 | 32,2% | 0,487 |
  | Test | subject1, 2, 10, 19, 20, 21 | 6.345 | 27,7% | 0,434 |

## 3. Methods

1. **Preprocessing.** FFmpeg mengambil satu frame per detik (`fps=1:start_time=0`, frame ke-n ≈ detik ke-n) dengan lebar 320 px.
   - Frame ditulis ke folder sementara, lalu baru dipindahkan setelah lolos pemeriksaan, sehingga proses yang terputus tidak meninggalkan output setengah jadi.
   - `manifest.csv` dibangun ulang dari `gt.txt`. Reuse memerlukan hash video, filter dan versi FFmpeg, serta hash JPEG yang sesuai; checkpoint juga memeriksa isi gambar. Cache lama tanpa identitas ini diekstrak ulang.
   - Seluruh frame diubah ukurannya menjadi **192 × 144** (4:3, tanpa padding). Model utama memakai skala RGB [-1, 1]. V6 menguji kanal tambahan [0, 1] berisi selisih intensitas absolut terhadap frame satu detik sebelumnya. Kanal ini nol di awal video atau setelah jeda. Flip dan color jitter memakai parameter yang sama untuk kedua frame saat training.
2. **Model utama, non-pretrained.** `examwatch_cnn` adalah CNN rancangan sendiri dengan desain blok yang terinspirasi MobileNetV3: stem konvolusi, 11 blok inverted residual (depthwise-separable, sebagian dengan squeeze-excite), lalu head 1 logit.
   - Dilatih 100% dari inisialisasi acak (Kaiming). Blok residual dimulai sebagai identitas.
   - Ukuran: **545.405 parameter / 33,0 juta MAC** untuk RGB dan **545.549 parameter / 34,0 juta MAC** untuk RGB + gerak per input 192 × 144. Kedua angka MAC hanya menghitung CNN.
3. **Pembanding pretrained.** MobileNetV3-Small torchvision dengan bobot ImageNet dan head diganti menjadi 1 logit.
   - Ukuran: 1.518.881 parameter, 32,1 juta MAC, 5,79 MiB.
   - Di-fine-tune maksimal 20 epoch (warmup 1, patience 5) dengan learning rate 0,001. Selain itu, split, augmentasi, dan cara memilih epoch serta ambang sama dengan model utama.
   - Model utama memiliki 2,78 kali lebih sedikit parameter dan sekitar 2,8% lebih banyak MAC. Ukuran unduhan dan kebutuhan RAM diukur terpisah. Perbandingan kedua sistem tidak mengisolasi efek pretraining karena arsitektur, normalisasi dan jadwal training juga berbeda.
4. **Training.**
   - Optimizer AdamW, loss weighted BCE dengan `pos_weight` dari train, dan label smoothing 0,05. Langkah dengan loss atau gradien non-finite dilewati, dan checkpoint dengan bobot non-finite ditolak.
   - Augmentasi hanya pada train. Learning rate memakai warmup linear lalu cosine decay per step.
   - V6 mempertahankan konfigurasi kontrol v5: batch 64, learning rate 0,001, maksimal 50 epoch, patience 10, dan BCE berbobot kelas. Pertahankan `EVENT_WEIGHTING=False` pada kedua run agar perbandingan menguji fitur gerak.
   - Pilih akurasi per detik tertinggi di antara kandidat yang menandai maksimal 40% durasi dan 441 klip per 4.298 detik, mendeteksi minimal 58/83 kejadian, dengan recall gabungan ≥65% dan recall rata-rata peserta positif ≥53,62% (ambang persis dari acuan v3). Jika tidak ada yang layak, simpan hasil diagnostik dan jangan buka test. Pada akurasi sama, pilih recall peserta lebih tinggi, lalu lebih sedikit klip, detik, dan jendela lebih pendek.
   - `seed` (inisialisasi dan augmentasi) terpisah dari `split_seed`, sehingga seed training bisa diganti untuk mengukur variansi tanpa mengubah peserta di tiap split.
5. **Evaluasi.**
   - Jendela kausal 1, 3, 5, 9, atau 15 detik dan ambang dipilih di validasi dengan sasaran akurasi yang sama. Evaluasi menghitung ulang aturan pada CPU FP32, lalu memakainya tanpa perubahan pada test. Batas anggaran berlaku pada validasi; porsi aktual test bisa berbeda.
   - AP gabungan dan AP rata-rata per peserta dihitung dari skor mentah. AP per peserta memakai peserta yang memiliki kedua kelas.
   - Hasil penandaan: F1, F1 rata-rata per peserta, precision, recall, porsi frame yang ditandai, kejadian beranotasi yang tertandai minimal sekali (baris anotasi yang bersambung digabung menjadi satu kejadian), dan menit positif-palsu per jam video.
   - Rincian per peserta dan per kode perilaku, ditambah ukuran dan latensi CPU model.
   - Baseline: tandai semua (F1 = 2p/(1+p)) dan skor konstan (AP = p). Rincian per kode menunjukkan cakupan flag biner; tidak mengidentifikasi jenis perilaku. Interval multikode dapat menerima kredit bersama. Klip/jam dan menit di luar anotasi mengukur durasi video, bukan waktu kerja peninjau. Interval bootstrap diambil antar peserta, bukan antar frame.
6. **Kompresi dan deployment.** Setelah training utama selesai, `evaluate()` mengekspor CNN yang sama sebagai `examwatch_fp32.ts` dan `examwatch_fp16.ts`, memuat kembali keduanya, lalu memakai aturan (jendela dan ambang) model utama dari validation penuh. Tiap ekspor diperiksa pada 200 detik validation pertama terhadap model fp32 asli (selisih skor maksimum dan kecocokan flag) pada CPU, batch 1. Pemeriksaan sengaja tidak memakai seluruh split, karena fp16 di CPU x86 sekitar 20× lebih lambat dari fp32 (diukur 122 vs 7 ms per frame) dan akan menghabiskan 20–45 menit kuota GPU Kaggle. `compression.json` berisi ukuran artefak dan parameter/buffer, latensi, serta hasil pemeriksaan sampel itu. Penghematan RAM proses dan peningkatan kecepatan tidak diasumsikan dari ukuran bobot. Perangkat harus mendukung operasi FP16 pada CPU.

## 4. Performance Analysis

**[Hasil eksperimen v1 sampai v6](results/README.md)** memuat konfigurasi dan metrik validasi per versi. Hasil test hanya tersedia untuk v1.

**Kaggle v1** memakai input persegi 192 × 192 dan hanya CNN dari nol. Pada 6.345 detik test, F1 0,443 (tandai semua: 0,434); 74,0% video ditandai. Ini bukan hasil pipeline 192 × 144. Enam peserta test v2 pernah dipakai di v1 sehingga bukan holdout baru. Lihat [hasil eksperimen](results/README.md) untuk membedakan run.

Simpan artefak terpilih sesuai petunjuk di [`results/`](results/) dan [`models/`](models/). Jangan commit video, frame, manifest asli, atau output sel berisi gambar peserta. Kaggle mencantumkan lisensi dataset sebagai *Unknown*, jadi periksa izin sumber sebelum membagikan data turunan atau bobot.

## 5. Coding

Seluruh pipeline ada di satu notebook: [`examwatch_lite.ipynb`](examwatch_lite.ipynb). Notebook ini mendeteksi sendiri apakah berjalan di Kaggle atau lokal.

| Bagian notebook | Isi |
|---|---|
| 0. Persiapan | Lokasi data, folder eksperimen, dan `TRAIN_MODELS` (bawaan: `False`) |
| 1–3. Data dan EDA | Audit video, ekstraksi 1 FPS, histogram, distribusi label per bagian dan per peserta, garis waktu, serta grafik kecerahan dan perubahan intensitas dari data pelatihan dan validasi |
| 4. Contoh webcam | Tiga pasangan cuplikan MP4 dan frame dari peserta pelatihan, dengan label dan kode anotasi |
| 5. Aturan bersama | Fungsi pelatihan, evaluasi, dan penandaan |
| 6–7. Model | CNN lalu MobileNet; kurva loss, ringkasan model, tabel metrik, aturan penandaan dan matriks konfusi di sel masing-masing |
| 8. Perbandingan | Metrik kedua model, F1 per peserta, dan garis waktu prediksi pada cuplikan validasi yang sama |
| 9. Uji akhir | Opsional untuk eksperimen baru, setelah kedua model yang diminta memenuhi syarat validasi |

### Kaggle

1. Impor `examwatch_lite.ipynb` dan tambahkan `raajanwankhade/oep-dataset` di **Add Input**. Pilih **Save Version → Save & Run All**. Grafik disimpan di `/kaggle/working/examwatch_lite/<RUN_NAME>/visualisasi/`. Frame sementara disimpan di `/tmp`; MP4 dan PNG contoh webcam hanya diekspor jika `SHOW_WEBCAM_EXAMPLES=True`.
2. **Presentasi tanpa model:** pertahankan `TRAIN_MODELS=False` dan lampirkan arsip `results/version_3/` sebagai Input Kaggle dengan struktur `version_3/<model>/`. Tambahkan `validation_predictions.csv` ke folder kedua model bila garis waktu prediksi diperlukan. Salinan yang sudah dieksekusi dapat menampilkan hasil arsip tanpa Input tambahan.
3. **Pelatihan baru:** ubah `TRAIN_MODELS=True`, pilih GPU, dan aktifkan internet untuk mengunduh bobot ImageNet. Setiap **Run All** memulai CNN RGB lalu MobileNet RGB di folder eksperimen baru. Biarkan `FINAL_TEST=False` selama pemilihan model.

Hasil per model mencakup `best.pt`, `last.pt`, `config.json`, `history.csv`, `status.json`, `metrik_validasi.csv`, dan `validation_predictions.csv`. Evaluasi uji menambah `metrik_uji.csv`, `test_predictions.csv`, dan `final_protocol.json`. Tabel terbaca di notebook, dan semua gambar yang ditampilkan tersimpan satu kali di folder `visualisasi/`.

### Lokal

```bash
python -m pip install -r requirements.txt   # plus FFmpeg dan FFprobe di PATH
```

Taruh dataset di `dataset/`. Isinya boleh langsung `dataset/subject1/...` atau masih `dataset/OEP database/subject1/...`. Buka notebook dari root repo, lalu pilih *Run All*. Frame ditulis ke `data/`; hasil dan visualisasi ke `local_outputs/<RUN_NAME>/`. Tabel metrik tampil langsung di notebook. Untuk benchmark video-ke-flag, salin artefak `.ts` dan `.json` pasangannya, lalu jalankan pada mesin yang ingin diukur:

```bash
python review_video.py local_outputs/oep_v6_motion/examwatch_cnn/examwatch_fp32.ts dataset/subject1/Yousef1.avi --target host
```

Perintah mengukur pemrosesan offline termasuk ekstraksi JPEG sementara, decode, preprocessing, inferensi dan smoothing. `review_video.py` memakai setelan fitur gerak dari JSON pasangan. RSS puncak adalah sampel proses Python beserta FFmpeg; persentase CPU hanya untuk proses Python. Jalankan lagi dengan `examwatch_fp16.ts` untuk perbandingan. Belum ada pengukuran pada papan embedded fisik.

### Eksperimen dan resume

- Menjalankan ulang sel pelatihan dalam sesi yang sama memakai `last.pt` di folder eksperimen aktif. Menjalankan ulang seluruh notebook membuat folder baru. `status.json` mencatat epoch aktual dan alasan berhenti.
- Mengubah hyperparameter pada `RUN_NAME` yang sama akan ditolak dengan pesan yang jelas. Untuk eksperimen baru, pakai `RUN_NAME` baru.
- `workers` dan path boleh berbeda saat melanjutkan pelatihan, selama manifest dan pembagian peserta cocok. Gunakan `last.pt` untuk melanjutkan pelatihan dan `best.pt` untuk evaluasi. Untuk checkpoint eksperimen terdahulu, gunakan notebook versi asal.

### Tes

```bash
python -m unittest discover -s tests
```

Tes memuat sel `definitions` langsung dari notebook dan berjalan di CPU dengan data sintetis. Cakupannya:

- label, kode, dan batas interval;
- split per peserta;
- metrik, smoothing, dan event;
- ukuran model;
- bukti bahwa model utama tidak pernah memakai bobot pralatih;
- tabel dan grafik EDA pada manifest sintetis, termasuk bukti bahwa frame test tidak dibaca;
- training, evaluasi, resume yang identik, dan perbandingan;
- ekstraksi FFmpeg sungguhan. Tes ini dilewati jika FFmpeg tidak terpasang.
