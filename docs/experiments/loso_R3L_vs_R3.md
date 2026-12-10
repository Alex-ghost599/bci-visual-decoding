4 paired folds

| track | metric | R3 | R3L | diff | folds R3L > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 6.56 | +0.45 +- 0.24 | 3/4 |
| zero | val single Top-5 | 19.75 | 20.26 | +0.51 +- 0.49 | 2/4 |
| zero | test single Top-1 (descr.) | 5.85 | 6.21 | +0.36 +- 0.16 | 4/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 22.37 | +1.37 +- 0.97 | 2/4 |
| cal300 | val single Top-1 | 8.65 | 8.95 | +0.30 +- 0.37 | 2/4 |
| cal300 | val single Top-5 | 24.89 | 25.06 | +0.17 +- 0.35 | 2/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 7.67 | +0.24 +- 0.36 | 3/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 31.75 | -1.00 +- 1.65 | 1/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   R3L 7.20 / 9.30
  sub-03: R3 6.05 / 9.30   R3L 6.75 / 10.45
  sub-05: R3 4.40 / 6.50   R3L 4.15 / 6.35
  sub-07: R3 7.35 / 10.15   R3L 8.15 / 9.70
