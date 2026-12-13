# Bobot model

Bobot Kaggle v1 tersimpan dalam arsip privat; gunakan preprocessing dan notebook v1 untuk memuatnya. Untuk run 192 × 144, `best.pt` dan `last.pt` berada di direktori privat model, terpisah dari ZIP agregat. Ekspor deployment model utama: `examwatch_fp32.ts` atau `examwatch_fp16.ts` beserta JSON pasangannya. Jangan distribusikan bobot tanpa izin sumber data.

Untuk memakai ekspor CNN, gunakan [`review_video.py`](../review_video.py) dengan berkas `.ts` dan JSON pasangannya. Untuk checkpoint `.pt`, muat arsitektur dan bobot dari `best.pt`; ambang serta jendela perataan hasil evaluasi tersimpan di `metrik_validasi.csv`.
