import base64
import pickle
import subprocess

import altair as alt
import streamlit as st

from pipeline import (
    ARCHIVE, CLASS_CLIPS, EXAMPLES, LABEL_NAMES, MODELS, ROOT, SPLITS, VALIDATION_SUBJECTS, archive_metrics,
    archive_predictions, class_clip, codes_at, count_flags, eda_runs, example_pair, infer, intervals, label_seconds,
    read_annotations, webcam_videos,
)


MODEL_NAMES = list(MODELS.values())
# The gray reference and two model colors distinguish tracks and stay consistent in both charts.
COLORS = ['#777b82', '#367fc0', '#b96632']
# Warna kelas sama dengan notebook EDA.
LABEL_COLORS = ['#a6adb5', '#0072b2', '#b94700', '#007b59', '#cc79a7', '#e69f00', '#333333']
ARCHIVE_ERRORS = (OSError, ValueError, KeyError, TypeError)
COUNT_COLUMNS = ('Detik tertangkap', 'Detik terlewat', 'Detik ditandai di luar anotasi')


def timecode(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f'{minutes:02d}:{seconds:02d}'


def span(start, end):
    return f'{timecode(start)}–{timecode(end)}'


def thousands(number):
    return f'{number:,}'.replace(',', '.')


def show_eda():
    st.title('Eksplorasi Data OEP')
    st.write('Enam kelas perilaku dari webcam dan wearcam pada 1 FPS, sesuai notebook `examwatch_lite_eda.ipynb`.')
    try:
        runs = eda_runs()
        totals = label_seconds(runs)
    except ARCHIVE_ERRORS as error:
        st.error(f'Ringkasan EDA tidak dapat dibaca. {error}')
        return
    everything = sum(sum(counts.values()) for counts in totals.values())
    overlap = sum(counts['overlap'] for counts in totals.values())
    figures = {'Peserta': len({row['subject'] for row in runs}), 'Pasangan frame': everything,
               'Sampel eksklusif': everything - overlap, 'Detik overlap': overlap}
    for col, (name, value) in zip(st.columns(4), figures.items(), strict=True):
        col.metric(name, thousands(value))

    split = st.radio('Split', ['semua', *SPLITS], horizontal=True)
    chosen = SPLITS if split == 'semua' else (split,)
    color = alt.Color('Kelas:N', scale=alt.Scale(domain=list(LABEL_NAMES.values()), range=LABEL_COLORS))

    st.header(f'Distribusi kelas · {split}')
    counts = {code: sum(totals[name][code] for name in chosen) for code in LABEL_NAMES}
    bars = alt.Chart(alt.Data(values=[
        {'Kelas': name, 'Detik': counts[code],
         'Label': f'{thousands(counts[code])} (' + f'{counts[code] / sum(counts.values()):.1%})'.replace('.', ',')}
        for code, name in LABEL_NAMES.items()
    ])).encode(
        x=alt.X('Detik:Q', title='Detik', scale=alt.Scale(domain=[0, max(counts.values()) * 1.15], nice=False),
                axis=alt.Axis(tickCount=5, labelExpr="replace(format(datum.value, ','), ',', '.')")),
        y=alt.Y('Kelas:N', title=None, sort=None, axis=alt.Axis(labelLimit=220, labelFontSize=13)),
        tooltip=['Kelas:N', 'Label:N'],
    )
    st.altair_chart((bars.mark_bar(size=20).encode(color=color.legend(None))
                     + bars.mark_text(align='left', dx=5, color='#777b82', fontSize=12).encode(text='Label:N')).properties(height=280))
    st.dataframe([{'Kelas': name, **{part: totals[part][code] for part in SPLITS},
                   'Total': sum(totals[part][code] for part in SPLITS)} for code, name in LABEL_NAMES.items()], hide_index=True)
    st.caption('Tabel selalu memuat ketiga split. Overlap berarti lebih dari satu kode aktif pada detik yang sama. '
               'Kode 5 tidak tersedia pada validation.')

    st.header(f'Garis waktu anotasi · {split}')
    records = [{'Peserta': f"S{row['subject']}", 'Split': row['split'], 'Awal': row['start'], 'Akhir': row['end'],
                'Kelas': LABEL_NAMES[row['label']], 'Kode': row['codes'], 'Waktu': span(row['start'], row['end'])}
               for row in runs if row['split'] in chosen]
    subjects = list(dict.fromkeys(row['Peserta'] for row in records))
    longest = max(row['Akhir'] for row in records)
    st.altair_chart(alt.Chart(alt.Data(values=records)).mark_bar(size=16).encode(
        x=alt.X('Awal:Q', title='Waktu video (mm:ss)', scale=alt.Scale(domain=[0, longest], nice=False),
                axis=alt.Axis(values=list(range(0, longest, 180)),
                              labelExpr="format(floor(datum.value / 60), '02d') + ':' + format(datum.value % 60, '02d')")),
        x2='Akhir:Q',
        y=alt.Y('Peserta:N', title=None, sort=subjects),
        color=color.legend(orient='top', title=None, columns=4, labelLimit=220),
        tooltip=['Peserta:N', 'Split:N', 'Kelas:N', 'Kode:N', 'Waktu:N'],
    ).properties(height=150 + 24 * len(subjects)))

    st.header('Contoh cuplikan enam kelas')
    code = st.selectbox('Kelas', list(CLASS_CLIPS), format_func=lambda key: f'{key}: {LABEL_NAMES[key]}')
    subject, start, end = CLASS_CLIPS[code]
    if class_clip(code).is_file():
        st.html('<style>main video { aspect-ratio: 8 / 3; }</style>')
        st.video(str(class_clip(code)), width=640, muted=True)
        st.caption(f'Webcam di kiri, wearcam di kanan · subject{subject} (train) · {span(start, end)}')
    else:
        st.info('Cuplikan kelas ini belum tersedia di `streamlit/assets/eda/`.')


def show_summary():
    st.title('Hasil arsip validasi')
    try:
        with st.spinner('Membaca metrik arsip…'):
            reports, source = archive_metrics()
            rows = []
            subjects = []
            for name, report in reports.items():
                events = report['events']
                rows.append({
                    'Model': name,
                    'Akurasi': report['accuracy'], 'Presisi': report['precision'], 'Recall': report['recall'],
                    'F1': report['f1'], 'Kejadian tertangkap': f"{events['events_detected']}/{events['events']}",
                    'Porsi video ditandai': report['flagged_share'],
                })
                subjects.extend({'Peserta': subject, 'Model': name, 'F1': report['per_subject'][subject]['f1']}
                                for subject in VALIDATION_SUBJECTS)
    except ARCHIVE_ERRORS as error:
        st.error(f'Ringkasan validasi tidak dapat dibaca. {error}')
        return

    percent = {name: st.column_config.NumberColumn(format='percent')
               for name in ('Akurasi', 'Presisi', 'Recall', 'Porsi video ditandai')}
    st.dataframe(rows, hide_index=True, column_config={**percent, 'F1': st.column_config.NumberColumn(format='%.3f')})
    st.caption('Metrik klasifikasi dihitung per detik. Kejadian dihitung tertangkap jika minimal satu detiknya ditandai. '
               f'Sumber: `{source.relative_to(ROOT).as_posix()}`.')

    st.header('F1 per peserta validasi')
    bars = alt.Chart(alt.Data(values=subjects)).mark_bar().encode(
        x=alt.X('Peserta:N', sort=list(VALIDATION_SUBJECTS), axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Model:N', sort=MODEL_NAMES),
        y=alt.Y('F1:Q', scale=alt.Scale(domain=[0, 1]), title='F1 per detik'),
        color=alt.Color('Model:N', scale=alt.Scale(domain=MODEL_NAMES, range=COLORS[1:]),
                        legend=alt.Legend(orient='top', direction='vertical', title=None)),
        tooltip=['Peserta:N', 'Model:N', alt.Tooltip('F1:Q', format='.3f')],
    ).properties(height=245)
    st.altair_chart(bars)
    with st.expander('Lihat nilai F1 per peserta'):
        st.dataframe(subjects, hide_index=True, column_config={'F1': st.column_config.NumberColumn(format='%.3f')})


def show_comparison():
    st.title('Perbandingan per Peserta')
    st.write('Bandingkan anotasi OEP dengan prediksi kedua model dari arsip validasi v3.')
    subject = st.selectbox('Peserta validasi', VALIDATION_SUBJECTS)
    try:
        with st.spinner('Membaca prediksi arsip…'):
            tracks = archive_predictions(subject)
    except ARCHIVE_ERRORS as error:
        st.error(f'Garis waktu tidak tersedia. Periksa kedua validation_predictions.csv di {ARCHIVE.name}. {error}')
        return

    duration = len(tracks['Anotasi OEP'])
    default = (139, 269) if subject == 'subject4' and duration >= 269 else (0, duration)
    range_key = f'interval_{subject}'
    if subject == 'subject4' and default == (139, 269):
        st.button('Pilih contoh 02:19–04:29', on_click=st.session_state.update, args=({range_key: default},))
    start, end = st.slider('Rentang waktu (detik)', 0, duration, default, key=range_key)
    if start == end:
        st.info('Pilih rentang dengan durasi setidaknya satu detik.')
        return

    st.header(f'Garis waktu · {span(start, end)}')
    records = []
    for name, flags in tracks.items():
        records.append({'Baris': name, 'Awal': start, 'Akhir': end, 'Aktif': False, 'Waktu': span(start, end)})
        records.extend({'Baris': name, 'Awal': a, 'Akhir': b, 'Aktif': True, 'Waktu': span(a, b)}
                       for a, b in intervals(flags[start:end], start))
    data = alt.Chart(alt.Data(values=records)).encode(
        x=alt.X('Awal:Q', title='Waktu video (mm:ss)', scale=alt.Scale(domain=[start, end], nice=False),
                axis=alt.Axis(tickMinStep=1, tickCount=5,
                              labelExpr="format(floor(datum.value / 60), '02d') + ':' + format(datum.value % 60, '02d')")),
        x2='Akhir:Q',
        y=alt.Y('Baris:N', title=None, sort=list(tracks), axis=alt.Axis(labelLimit=160, labelFontSize=13)),
    )
    chart = data.transform_filter('!datum.Aktif').mark_bar(color='#777b82', opacity=0.18, size=23) + (
        data.transform_filter('datum.Aktif').mark_bar(size=23).encode(
            color=alt.Color('Baris:N', scale=alt.Scale(domain=list(tracks), range=COLORS), legend=None),
            tooltip=['Baris:N', 'Waktu:N'],
        )
    )
    st.altair_chart(chart.properties(height=138))
    labels = tracks['Anotasi OEP'][start:end]
    st.caption(f'Dari {end - start} detik pada rentang ini, {sum(labels)} detik beranotasi. '
               'Balok berwarna menunjukkan anotasi aktif atau bagian yang ditandai model, sesuai baris.')
    rows = [{'Model': name, **dict(zip(COUNT_COLUMNS, count_flags(labels, tracks[name][start:end]), strict=True))}
            for name in MODEL_NAMES]
    st.dataframe(rows, hide_index=True)

    video = webcam_videos().get(subject)
    if video is None:
        st.info(f'Video webcam {subject} belum tersedia di `streamlit/assets/video_validasi/`.')
        return
    selection = (subject, start, end)
    if st.button('Putar cuplikan', type='primary'):
        st.session_state.comparison_clip = selection
    clip = st.session_state.get('comparison_clip')
    if clip == selection:
        st.video(str(video), start_time=start, end_time=end, width=640, autoplay=True, muted=True)


def show_examples():
    st.title('Contoh Cuplikan OEP')
    st.write('Dua cuplikan tanpa audio dari webcam peserta yang sama, berdasarkan anotasi data pelatihan OEP.')
    subject = st.selectbox('Peserta contoh', list(EXAMPLES))
    st.caption('Label 0 berarti tidak ada anotasi aktif. Satu frame saja tidak cukup untuk menyimpulkan '
               'apakah peserta mencontek.')
    if st.button('Tampilkan contoh', type='primary'):
        st.session_state.pop('example_media', None)
        try:
            with st.spinner('Menyiapkan dua cuplikan dan frame contoh…'):
                st.session_state.example_media = (subject, example_pair(subject))
        except (OSError, ValueError) as error:
            st.error(f'Contoh tidak dapat dimuat. {error}')
    media = st.session_state.get('example_media')
    if media is None or media[0] != subject:
        st.info('Pilih peserta lalu klik Tampilkan contoh untuk memuat kedua cuplikan.')
        return

    titles = ('Label 0: di luar anotasi', 'Label 1: di dalam anotasi')
    for col, title, (start, end, second), (clip, frame, codes) in zip(
        st.columns(2), titles, EXAMPLES[subject], media[1], strict=True,
    ):
        with col:
            st.header(title)
            st.caption(f'{subject} · {span(start, end)}')
            st.video(clip)
            image = base64.b64encode(frame).decode('ascii')
            st.html(f'<img src="data:image/jpeg;base64,{image}" width="320" height="240" '
                    f'alt="{title}, frame webcam {subject} pada {timecode(second)}" '
                    'style="width:100%;height:auto;aspect-ratio:4/3">')
            st.caption(f'Frame {timecode(second)} · Kode OEP: {codes or "tidak aktif"}')


def show_demo():
    st.title('Demo Inferensi')
    st.write('Kedua model menganalisis frame yang sama pada 1 FPS. Penandaan menunjukkan bagian yang perlu ditinjau.')
    videos = webcam_videos()
    subject = st.selectbox('Sumber video', [None, *videos], format_func=lambda name: name or 'Unggah video lokal')
    video = videos.get(subject)
    uploaded = st.file_uploader('Pilih video dari perangkat', type=['mp4', 'avi', 'mkv', 'mov', 'webm']) if subject is None else None
    if video is None and uploaded is None:
        st.info('Pilih video validasi yang tersedia atau unggah video untuk memulai.')
        return
    if video is not None:
        st.caption('Video validasi telah dikompresi untuk deploy. Hasil inferensi demo dapat berbeda dari arsip.')

    source = (subject, video) if video is not None else (uploaded.name, uploaded.file_id)
    if st.button('Analisis video', type='primary'):
        st.session_state.pop('demo_predictions', None)
        try:
            with st.spinner('Mengambil frame 1 FPS dan menjalankan kedua model…'):
                st.session_state.demo_predictions = (source, infer(video, uploaded))
        except (ARCHIVE_ERRORS + (ImportError, RuntimeError, subprocess.SubprocessError, pickle.UnpicklingError)) as error:
            st.error(f'Analisis tidak dapat dijalankan. Periksa video, bobot v3, serta instalasi PyTorch, '
                     f'torchvision dan FFmpeg. {error}')
    result = st.session_state.get('demo_predictions')
    if result is None or result[0] != source:
        return

    st.header('Hasil inferensi demo')
    tracks = result[1]
    length = len(next(iter(tracks.values())))
    st.caption(f'{length} detik dianalisis pada 1 FPS.')
    st.markdown('**Bagian yang perlu ditinjau**')
    for name, flags in tracks.items():
        st.markdown(f'**{name}** · {sum(flags)} detik ditandai')
        ranges = [{'Mulai': timecode(start), 'Akhir (eksklusif)': timecode(end), 'Durasi (detik)': end - start}
                  for start, end in intervals(flags)]
        if ranges:
            st.dataframe(ranges, hide_index=True)
        else:
            st.caption('Tidak ada rentang yang ditandai.')

    gt = video.with_name('gt.txt') if video is not None else None
    try:
        annotations = read_annotations(gt) if gt is not None and gt.is_file() else None
        if annotations is not None and any(end > length + 1 for _, end, _ in annotations):
            raise ValueError('Rentang gt.txt melampaui durasi video.')
    except ARCHIVE_ERRORS as error:
        st.warning(f'Metrik terhadap label dilewati. {error}')
        return
    if annotations is None:
        st.caption('Tidak ada anotasi OEP yang cocok untuk video ini. Metrik terhadap label tidak dihitung.')
        return

    labels = [bool(codes_at(annotations, second)) for second in range(length)]
    st.markdown('**Metrik demo terhadap anotasi OEP**')
    rows = []
    for name, flags in tracks.items():
        hit, missed, outside = count_flags(labels, flags)
        rows.append({'Model': name, 'F1 per detik': 2 * hit / max(1, 2 * hit + missed + outside),
                     **dict(zip(COUNT_COLUMNS, (hit, missed, outside), strict=True))})
    st.dataframe(rows, hide_index=True, column_config={'F1 per detik': st.column_config.NumberColumn(format='%.3f')})


def main():
    st.set_page_config(page_title='ExamWatch-Lite', layout='wide')
    st.html('<style>main video { aspect-ratio: 4 / 3; object-fit: contain; }</style>')
    st.sidebar.header('ExamWatch-Lite')
    st.sidebar.caption('Arsip validasi · Dataset MSU OEP')
    page = st.navigation([
        st.Page(show_comparison, title='Perbandingan per Peserta', default=True),
        st.Page(show_eda, title='Eksplorasi Data OEP'),
        st.Page(show_summary, title='Ringkasan Validasi'),
        st.Page(show_examples, title='Contoh Cuplikan OEP'),
        st.Page(show_demo, title='Demo Inferensi'),
    ])
    page.run()


if __name__ == '__main__':
    main()
