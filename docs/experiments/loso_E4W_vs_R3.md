4 paired folds

| track | metric | R3 | E4W | diff | folds E4W > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 6.97 | +0.86 +- 0.23 | 4/4 |
| zero | val single Top-5 | 19.75 | 21.89 | +2.14 +- 1.13 | 3/4 |
| zero | test single Top-1 (descr.) | 5.85 | 6.28 | +0.43 +- 0.46 | 3/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 34.62 | +13.62 +- 3.73 | 4/4 |
| cal300 | val single Top-1 | 8.65 | 7.95 | -0.70 +- 0.37 | 1/4 |
| cal300 | val single Top-5 | 24.89 | 23.46 | -1.43 +- 1.20 | 1/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 6.73 | -0.70 +- 0.60 | 2/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 36.50 | +3.75 +- 3.74 | 3/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   E4W 6.95 / 7.60
  sub-03: R3 6.05 / 9.30   E4W 7.15 / 9.70
  sub-05: R3 4.40 / 6.50   E4W 5.10 / 5.25
  sub-07: R3 7.35 / 10.15   E4W 8.70 / 9.25
