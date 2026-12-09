4 paired folds

| track | metric | R3 | SESavail | diff | folds SESavail > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 4.94 | -1.17 +- 0.18 | 0/4 |
| zero | val single Top-5 | 19.75 | 16.94 | -2.81 +- 0.90 | 0/4 |
| zero | test single Top-1 (descr.) | 5.85 | 4.69 | -1.16 +- 0.43 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 34.12 | +13.12 +- 4.22 | 4/4 |
| cal300 | val single Top-1 | 8.65 | 4.94 | -3.71 +- 0.34 | 0/4 |
| cal300 | val single Top-5 | 24.89 | 16.94 | -7.95 +- 0.30 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 4.69 | -2.74 +- 0.21 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 34.12 | +1.37 +- 3.72 | 3/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   SESavail 5.20 / 5.20
  sub-03: R3 6.05 / 9.30   SESavail 4.60 / 4.60
  sub-05: R3 4.40 / 6.50   SESavail 3.30 / 3.30
  sub-07: R3 7.35 / 10.15   SESavail 6.65 / 6.65
