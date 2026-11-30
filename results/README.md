# Hasil eksperimen

Hasil evaluasi pada dataset OEP belum tersedia. Setelah notebook dijalankan, ekstrak `examwatch_lite_results.zip` ke `results/<RUN_NAME>/`, misalnya `results/run1/`. Commit berkas berikut:

- `PERBANDINGAN.md`, yaitu tabel model utama, pembanding pretrained, dan baseline "tandai semua frame".
- Untuk setiap model (`examwatch_cnn/`, `mobilenet_v3_small_imagenet/`):
  - `HASIL.md`, `summary.json`, `config.json`, `splits.json`, `data_summary.csv`, `history.csv`;
  - `validation_metrics.json`, `test_metrics.json`, `learning_curves.png`, `test_confusion_matrix.png`.

Jangan commit `*_predictions.csv` (prediksi per detik per peserta) dan `best.pt`; bobot dibahas di [`models/`](../models/). Di `HASIL.md` model utama, tambahkan tautan versi notebook Kaggle dan analisis kesalahannya.
