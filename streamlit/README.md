# Deploy Streamlit

Folder `assets/` berisi metrik dan prediksi validasi v3, model, video validasi terkompresi tanpa audio, dan contoh cuplikan OEP. Semua media mengandung data peserta. Pastikan izin dataset memperbolehkan distribusi video, frame, anotasi, prediksi, dan bobot sebelum mengunggahnya ke GitHub atau membuka aplikasi untuk publik.

Jalankan dari root proyek dengan Python 3.13:

```powershell
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/demo_streamlit.py
```

Halaman **Eksplorasi Data OEP** mengikuti `examwatch_lite_eda.ipynb`: distribusi enam kelas, garis waktu anotasi, dan cuplikan webcam/wearcam. Datanya ada di `assets/eda/`, diringkas dari `output/dual_view_eda/` dengan label asli dataset.

Inferensi memerlukan FFmpeg di PATH. Di Streamlit Community Cloud, `packages.txt` di root memasang FFmpeg. Pilih `streamlit/demo_streamlit.py` sebagai main file dan Python 3.13 saat deploy. Aplikasi memakai file di dalam `streamlit/assets/`, bukan dataset atau hasil Kaggle lokal.

Video validasi dikompresi menjadi H.264, 320 piksel, 5 FPS, tanpa audio. Metrik dan prediksi arsip tetap berasal dari hasil v3 asli, bukan dari video terkompresi; hasil inferensi demo pada video terkompresi dapat berbeda. Video unggahan tanpa anotasi ditampilkan tanpa metrik terhadap label.

Periksa aset sebelum deploy:

```powershell
python streamlit/check_demo.py
```
