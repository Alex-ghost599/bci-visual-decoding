4 paired folds

| track | metric | STACKc2 | STACKC | diff | folds STACKC > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 7.12 | -1.02 +- 0.53 | 1/4 |
| zero | val single Top-5 | 24.52 | 21.71 | -2.81 +- 0.75 | 0/4 |
| zero | test single Top-1 (descr.) | 7.12 | 6.32 | -0.81 +- 0.25 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 45.25 | -2.00 +- 1.93 | 2/4 |
| cal300 | val single Top-1 | 9.04 | 8.37 | -0.66 +- 0.22 | 0/4 |
| cal300 | val single Top-5 | 27.37 | 25.06 | -2.31 +- 0.58 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 7.43 | -0.41 +- 0.30 | 1/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 51.62 | -1.12 +- 1.39 | 1/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKC 6.10 / 8.25
  sub-03: STACKc2 9.40 / 10.85   STACKC 7.85 / 9.90
  sub-05: STACKc2 5.35 / 6.65   STACKC 5.60 / 6.45
  sub-07: STACKc2 9.60 / 9.30   STACKC 8.95 / 8.90
