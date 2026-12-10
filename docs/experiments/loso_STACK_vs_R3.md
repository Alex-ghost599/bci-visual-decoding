4 paired folds

| track | metric | R3 | STACK | diff | folds STACK > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 8.19 | +2.07 +- 0.53 | 4/4 |
| zero | val single Top-5 | 19.75 | 24.79 | +5.04 +- 1.38 | 4/4 |
| zero | test single Top-1 (descr.) | 5.85 | 7.02 | +1.17 +- 0.50 | 4/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 47.37 | +26.37 +- 5.61 | 4/4 |
| cal300 | val single Top-1 | 8.65 | 7.44 | -1.21 +- 0.20 | 0/4 |
| cal300 | val single Top-5 | 24.89 | 23.64 | -1.25 +- 1.23 | 2/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 6.34 | -1.09 +- 0.53 | 1/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 47.62 | +14.87 +- 6.02 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   STACK 8.35 / 7.55
  sub-03: R3 6.05 / 9.30   STACK 9.60 / 8.45
  sub-05: R3 4.40 / 6.50   STACK 5.45 / 5.40
  sub-07: R3 7.35 / 10.15   STACK 9.35 / 8.35
