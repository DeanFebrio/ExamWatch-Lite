# Hasil eksperimen

**[Kaggle v2: laporan dan artefak validasi](version_2/README.md).** Konfigurasi, CSV per epoch, grafik, metrik kedua model, dan pengukuran FP32/FP16 untuk CNN utama. Hasil ini terpisah dari pilot CPU satu epoch di bawah.

**Pilot OEP v2 pada CPU (192 × 144).** Kedua model dilatih satu epoch pada 14 peserta (batch 32, tanpa warmup) dan dinilai pada 4 peserta validation. AP gabungan / AP rata-rata per peserta: CNN utama dari nol **0,4297 / 0,4156**; MobileNetV3-Small dengan bobot awal ImageNet **0,5286 / 0,4189**. Sumber: `local_outputs/oep_cpu_pilot/<arsitektur>/history.csv`. Pilot ini memeriksa pipeline; test tidak dibuka dan hasil satu epoch tidak menetapkan model mana yang akan unggul setelah pelatihan penuh.

Hasil OEP Kaggle v1 (192 × 192) ada di arsip privat `kaggle results/version 1/`, diringkas di [README proyek](../README.md#4-performance-analysis). Pipeline baru (192 × 144) memisahkan validation dan test. Simpan hasil final dari `examwatch_aggregate.zip` ke `results/<RUN_NAME>/`. Berkas utamanya:

- `PERBANDINGAN.md`, yaitu tabel model utama, pembanding pretrained, dan baseline "tandai semua frame".
- Untuk setiap model (`examwatch_cnn/`, `mobilenet_v3_small_imagenet/`):
  - `HASIL.md`, `summary.json`, `config.json`, `splits.json`, `data_summary.csv`, `history.csv`;
  - `validation_metrics.json`, `test_metrics.json`, `learning_curves.png`, `test_confusion_matrix.png`, `status.json`, `final_protocol.json`; untuk model utama juga `compression.json`.

Jangan commit `*_predictions.csv` (prediksi per detik per peserta) dan `best.pt`; bobot dibahas di [`models/`](../models/). Di `HASIL.md` model utama, tambahkan tautan versi notebook Kaggle dan analisis kesalahannya.
