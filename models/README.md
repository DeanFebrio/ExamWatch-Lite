# Bobot model

Bobot hasil training pada dataset OEP belum tersedia. Setelah evaluasi, salin `examwatch_cnn/best.pt` dari `examwatch_lite_results.zip` ke `models/<RUN_NAME>/examwatch_cnn/best.pt`, dengan syarat izin distribusi dataset memungkinkan. Ukurannya sekitar 2,2 MiB. Bobot pembanding pretrained tidak perlu di-commit.

Cara memuatnya ada di bagian "Memakai bobot" pada `HASIL.md`. Singkatnya: jalankan sel `definitions` di [`examwatch_lite.ipynb`](../examwatch_lite.ipynb), lalu panggil `build_model(checkpoint["architecture"])`, `load_state_dict`, dan pakai ambang serta jendela smoothing dari `summary.json`.
