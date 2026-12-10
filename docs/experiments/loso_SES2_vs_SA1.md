4 paired folds

| track | metric | SA1 | SES2 | diff | folds SES2 > SA1 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.60 | 6.84 | +0.24 +- 0.29 | 2/4 |
| zero | val single Top-5 | 20.49 | 22.01 | +1.52 +- 0.45 | 4/4 |
| zero | test single Top-1 (descr.) | 5.56 | 5.84 | +0.29 +- 0.22 | 3/4 |
| zero | test 80-avg Top-1 (descr.) | 31.12 | 44.37 | +13.25 +- 2.24 | 4/4 |
| cal300 | val single Top-1 | 6.60 | 6.84 | +0.24 +- 0.29 | 2/4 |
| cal300 | val single Top-5 | 20.49 | 22.01 | +1.52 +- 0.45 | 4/4 |
| cal300 | test single Top-1 (descr.) | 5.56 | 5.84 | +0.29 +- 0.22 | 3/4 |
| cal300 | test 80-avg Top-1 (descr.) | 31.12 | 44.37 | +13.25 +- 2.24 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: SA1 6.65 / 6.65   SES2 7.15 / 7.15
  sub-03: SA1 7.00 / 7.00   SES2 7.90 / 7.90
  sub-05: SA1 4.65 / 4.65   SES2 4.25 / 4.25
  sub-07: SA1 8.10 / 8.10   SES2 8.05 / 8.05
