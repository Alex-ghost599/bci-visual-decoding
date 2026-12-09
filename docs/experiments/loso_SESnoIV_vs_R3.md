4 paired folds

| track | metric | R3 | SESnoIV | diff | folds SESnoIV > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 3.09 | -3.02 +- 0.47 | 0/4 |
| zero | val single Top-5 | 19.75 | 10.32 | -9.42 +- 1.34 | 0/4 |
| zero | test single Top-1 (descr.) | 5.85 | 2.48 | -3.37 +- 0.55 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 14.62 | -6.38 +- 4.17 | 1/4 |
| cal300 | val single Top-1 | 8.65 | 3.09 | -5.56 +- 0.59 | 0/4 |
| cal300 | val single Top-5 | 24.89 | 10.32 | -14.56 +- 0.98 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 2.48 | -4.95 +- 0.56 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 14.62 | -18.12 +- 3.65 | 0/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   SESnoIV 3.35 / 3.35
  sub-03: R3 6.05 / 9.30   SESnoIV 3.50 / 3.50
  sub-05: R3 4.40 / 6.50   SESnoIV 2.35 / 2.35
  sub-07: R3 7.35 / 10.15   SESnoIV 3.15 / 3.15
