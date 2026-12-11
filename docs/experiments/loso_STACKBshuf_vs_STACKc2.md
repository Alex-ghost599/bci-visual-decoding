4 paired folds

| track | metric | STACKc2 | STACKBshuf | diff | folds STACKBshuf > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 3.14 | -5.01 +- 0.76 | 0/4 |
| zero | val single Top-5 | 24.52 | 10.87 | -13.65 +- 1.80 | 0/4 |
| zero | test single Top-1 (descr.) | 7.12 | 5.51 | -1.62 +- 0.19 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 38.75 | -8.50 +- 1.04 | 0/4 |
| cal300 | val single Top-1 | 9.04 | 3.60 | -5.44 +- 0.66 | 0/4 |
| cal300 | val single Top-5 | 27.37 | 12.30 | -15.07 +- 1.67 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 5.73 | -2.11 +- 0.40 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 41.25 | -11.50 +- 2.30 | 0/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKBshuf 3.40 / 3.55
  sub-03: STACKc2 9.40 / 10.85   STACKBshuf 2.95 / 3.90
  sub-05: STACKc2 5.35 / 6.65   STACKBshuf 2.40 / 2.90
  sub-07: STACKc2 9.60 / 9.30   STACKBshuf 3.80 / 4.05
