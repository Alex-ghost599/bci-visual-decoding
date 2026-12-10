4 paired folds

| track | metric | R3 | SA1rccal | diff | folds SA1rccal > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 7.16 | +1.05 +- 0.46 | 4/4 |
| zero | val single Top-5 | 19.75 | 22.29 | +2.54 +- 1.25 | 4/4 |
| zero | test single Top-1 (descr.) | 5.85 | 6.34 | +0.49 +- 0.54 | 2/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 36.12 | +15.13 +- 4.90 | 4/4 |
| cal300 | val single Top-1 | 8.65 | 7.82 | -0.82 +- 0.63 | 1/4 |
| cal300 | val single Top-5 | 24.89 | 24.75 | -0.14 +- 1.37 | 2/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 7.11 | -0.32 +- 0.71 | 2/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 36.37 | +3.62 +- 3.80 | 2/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   SA1rccal 6.80 / 8.30
  sub-03: R3 6.05 / 9.30   SA1rccal 7.90 / 10.05
  sub-05: R3 4.40 / 6.50   SA1rccal 4.75 / 4.70
  sub-07: R3 7.35 / 10.15   SA1rccal 9.20 / 8.25
