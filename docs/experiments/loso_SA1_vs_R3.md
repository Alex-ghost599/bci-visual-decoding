4 paired folds

| track | metric | R3 | SA1 | diff | folds SA1 > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 6.60 | +0.49 +- 0.22 | 3/4 |
| zero | val single Top-5 | 19.75 | 20.49 | +0.74 +- 0.65 | 2/4 |
| zero | test single Top-1 (descr.) | 5.85 | 5.56 | -0.29 +- 0.39 | 1/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 31.12 | +10.12 +- 4.97 | 4/4 |
| cal300 | val single Top-1 | 8.65 | 6.60 | -2.05 +- 0.09 | 0/4 |
| cal300 | val single Top-5 | 24.89 | 20.49 | -4.40 +- 0.11 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 5.56 | -1.87 +- 0.27 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 31.12 | -1.62 +- 4.09 | 1/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   SA1 6.65 / 6.65
  sub-03: R3 6.05 / 9.30   SA1 7.00 / 7.00
  sub-05: R3 4.40 / 6.50   SA1 4.65 / 4.65
  sub-07: R3 7.35 / 10.15   SA1 8.10 / 8.10
