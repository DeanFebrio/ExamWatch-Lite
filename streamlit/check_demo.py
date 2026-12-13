from pipeline import EXAMPLES, MODELS, archive_metrics, archive_predictions, count_flags, example_pair, intervals, webcam_videos


def main():
    tracks = archive_predictions('subject4')
    start, end = 139, 269
    labels = tracks['Anotasi OEP'][start:end]
    assert sum(labels) == 130
    assert [count_flags(labels, tracks[name][start:end]) for name in MODELS.values()] == [(101, 29, 0), (0, 130, 0)]
    assert list(intervals([1, 0, 1, 1], start=139)) == [(139, 140), (141, 143)]

    reports, _ = archive_metrics()
    assert [round(reports[name]['f1'], 3) for name in MODELS.values()] == [0.644, 0.551]
    assert set(webcam_videos()) == {'subject4', 'subject5', 'subject11', 'subject18'}
    for subject, clips in EXAMPLES.items():
        assert all(clip and frame for clip, frame, _ in example_pair(subject)), subject
    print('Metrik, prediksi, video validasi dan enam cuplikan OEP tersedia.')


if __name__ == '__main__':
    main()
