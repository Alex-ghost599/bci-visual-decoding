4 paired folds

| track | metric | R3 | SES | diff | folds SES > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 3.80 | -2.31 +- 0.43 | 0/4 |
| zero | val single Top-5 | 19.75 | 12.25 | -7.50 +- 1.07 | 0/4 |
| zero | test single Top-1 (descr.) | 5.85 | 3.36 | -2.49 +- 0.53 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 20.37 | -0.63 +- 4.62 | 2/4 |
| cal300 | val single Top-1 | 8.65 | 3.80 | -4.85 +- 0.54 | 0/4 |
| cal300 | val single Top-5 | 24.89 | 12.25 | -12.64 +- 0.69 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 3.36 | -4.07 +- 0.50 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 20.37 | -12.37 +- 3.94 | 0/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   SES 4.45 / 4.45
  sub-03: R3 6.05 / 9.30   SES 4.40 / 4.40
  sub-05: R3 4.40 / 6.50   SES 2.55 / 2.55
  sub-07: R3 7.35 / 10.15   SES 3.80 / 3.80
