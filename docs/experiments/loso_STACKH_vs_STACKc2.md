4 paired folds

| track | metric | STACKc2 | STACKH | diff | folds STACKH > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 5.99 | -2.16 +- 0.82 | 0/4 |
| zero | val single Top-5 | 24.52 | 19.74 | -4.79 +- 2.30 | 0/4 |
| zero | test single Top-1 (descr.) | 7.12 | 5.65 | -1.47 +- 0.77 | 1/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 31.25 | -16.00 +- 5.52 | 0/4 |
| cal300 | val single Top-1 | 9.04 | 6.21 | -2.82 +- 0.99 | 0/4 |
| cal300 | val single Top-5 | 27.37 | 20.07 | -7.30 +- 2.67 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 5.87 | -1.97 +- 1.28 | 1/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 31.62 | -21.12 +- 6.71 | 0/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKH 7.10 / 7.45
  sub-03: STACKc2 9.40 / 10.85   STACKH 4.85 / 5.10
  sub-05: STACKc2 5.35 / 6.65   STACKH 4.35 / 4.45
  sub-07: STACKc2 9.60 / 9.30   STACKH 7.65 / 7.85
