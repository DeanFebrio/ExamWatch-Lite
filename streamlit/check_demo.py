from pipeline import EXAMPLES, MODELS, archive_predictions, codes_at, count_flags, intervals, read_annotations, webcam_videos


def main():
    tracks = archive_predictions('subject4')
    start, end = 139, 269
    labels = tracks['Anotasi OEP'][start:end]
    assert sum(labels) == 130
    assert [count_flags(labels, tracks[name][start:end]) for name in MODELS.values()] == [(101, 29, 0), (0, 130, 0)]
    assert list(intervals([1, 0, 1, 1], start=139)) == [(139, 140), (141, 143)]

    videos = webcam_videos()
    for subject, clips in EXAMPLES.items():
        annotations = read_annotations(videos[subject].with_name('gt.txt'))
        for label, (start, end, frame) in enumerate(clips):
            assert start <= frame < end
            assert all(bool(codes_at(annotations, t)) == label for t in range(start, end)), (subject, label)
    print('Rentang validasi subject4 dan enam cuplikan OEP cocok dengan arsip dan anotasi lokal.')


if __name__ == '__main__':
    main()
