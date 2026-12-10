4 paired folds

| track | metric | STACK | STACKc1 | diff | folds STACKc1 > STACK |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.19 | 8.12 | -0.06 +- 0.07 | 1/4 |
| zero | val single Top-5 | 24.79 | 24.56 | -0.23 +- 0.12 | 1/4 |
| zero | test single Top-1 (descr.) | 7.02 | 7.06 | +0.04 +- 0.08 | 3/4 |
| zero | test 80-avg Top-1 (descr.) | 47.37 | 47.50 | +0.13 +- 0.72 | 3/4 |
| cal300 | val single Top-1 | 7.44 | 8.87 | +1.44 +- 0.57 | 4/4 |
| cal300 | val single Top-5 | 23.64 | 27.21 | +3.58 +- 0.75 | 4/4 |
| cal300 | test single Top-1 (descr.) | 6.34 | 7.61 | +1.27 +- 0.16 | 4/4 |
| cal300 | test 80-avg Top-1 (descr.) | 47.62 | 52.63 | +5.00 +- 1.34 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACK 8.35 / 7.55   STACKc1 8.35 / 9.20
  sub-03: STACK 9.60 / 8.45   STACKc1 9.50 / 11.25
  sub-05: STACK 5.45 / 5.40   STACKc1 5.20 / 5.45
  sub-07: STACK 9.35 / 8.35   STACKc1 9.45 / 9.60
