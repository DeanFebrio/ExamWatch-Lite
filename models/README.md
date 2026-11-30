# Bobot model

Bobot Kaggle v1 tersimpan dalam arsip privat; gunakan preprocessing dan notebook v1 untuk memuatnya. Untuk run 192 × 144, `best.pt` dan `last.pt` berada di direktori privat model, terpisah dari ZIP agregat. Ekspor deployment model utama: `examwatch_fp32.ts` atau `examwatch_fp16.ts` beserta JSON pasangannya. Jangan distribusikan bobot tanpa izin sumber data.

Cara memuatnya ada di bagian "Memakai bobot" pada `HASIL.md`. Singkatnya: jalankan sel `definitions` di [`examwatch_lite.ipynb`](../examwatch_lite.ipynb), lalu panggil `build_model(checkpoint["architecture"])`, `load_state_dict`, dan pakai ambang serta jendela smoothing dari `summary.json`.
