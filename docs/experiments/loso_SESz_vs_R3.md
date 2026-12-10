4 paired folds

| track | metric | R3 | SESz | diff | folds SESz > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 5.79 | -0.32 +- 0.25 | 1/4 |
| zero | val single Top-5 | 19.75 | 18.59 | -1.16 +- 0.74 | 1/4 |
| zero | test single Top-1 (descr.) | 5.85 | 4.74 | -1.11 +- 0.42 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 31.12 | +10.12 +- 4.69 | 3/4 |
| cal300 | val single Top-1 | 8.65 | 5.79 | -2.86 +- 0.22 | 0/4 |
| cal300 | val single Top-5 | 24.89 | 18.59 | -6.30 +- 0.33 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 4.74 | -2.69 +- 0.38 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 31.12 | -1.62 +- 4.02 | 2/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   SESz 6.30 / 6.30
  sub-03: R3 6.05 / 9.30   SESz 5.95 / 5.95
  sub-05: R3 4.40 / 6.50   SESz 3.40 / 3.40
  sub-07: R3 7.35 / 10.15   SESz 7.50 / 7.50
