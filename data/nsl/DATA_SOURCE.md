# NSL-KDD data and taxonomy

Dataset attribution: Tavallaee, Bagheri, Lu and Ghorbani (2009),
DOI 10.1109/CISDA.2009.5356528.
Provider description and redistribution attribution requirement:
https://www.unb.ca/cic/datasets/nsl.html

Input mirror used by the supplied driver:
https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt
https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt

Training: 125,973 records. Test: 22,544 records. Each record has 41 features,
an attack label, and difficulty. Official source files remain separate.
SHA-256 training: 1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95
SHA-256 test: fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84

The explicit label mapping preserves the supplied implementation's convention:
httptunnel=R2L, worm=DoS, mailbomb=DoS. Mo et al. (2024), Table 3,
DOI 10.7717/peerj-cs.2152 uses this grouping. It differs from the convention
that assigns httptunnel to U2R and worm to R2L. Accordingly, this package's
test counts are Normal 9711, DoS 7460, Probe 2421, R2L 2885, U2R 67.
These conventions must not be interchanged when comparing minority scores.

The original input files contain cross-file shared records/features. They are
retained to preserve the official source boundary; no deduplication is silently
performed. This input convention does not imply complete statistical independence.

The accompanying label_mapping.csv gives each explicit raw-to-five-class mapping
and its separate full-training and full-test counts. These counts are before sampling.
