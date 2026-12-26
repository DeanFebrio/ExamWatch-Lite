from pipeline import (
    CLASS_CLIPS, EXAMPLES, MODELS, archive_metrics, archive_predictions, class_clip, count_flags, eda_runs,
    example_pair, intervals, label_seconds, webcam_videos,
)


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

    # Detik eksklusif + overlap per split dari notebook EDA bagian 4.
    assert {split: list(counts.values()) for split, counts in label_seconds(eda_runs()).items()} == {
        'train': [10910, 737, 1424, 931, 81, 296, 114],
        'validation': [2914, 68, 803, 292, 0, 71, 150],
        'test': [4586, 316, 1123, 166, 25, 61, 68],
    }
    assert all(class_clip(code).is_file() for code in CLASS_CLIPS)
    print('Metrik, prediksi, video validasi, cuplikan OEP dan ringkasan EDA tersedia.')


if __name__ == '__main__':
    main()
