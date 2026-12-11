4 paired folds

| track | metric | STACKc2 | STACKB | diff | folds STACKB > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 2.69 | -5.46 +- 0.94 | 0/4 |
| zero | val single Top-5 | 24.52 | 10.84 | -13.69 +- 1.80 | 0/4 |
| zero | test single Top-1 (descr.) | 7.12 | 5.62 | -1.51 +- 0.23 | 0/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 40.12 | -7.13 +- 2.02 | 0/4 |
| cal300 | val single Top-1 | 9.04 | 3.31 | -5.72 +- 0.65 | 0/4 |
| cal300 | val single Top-5 | 27.37 | 12.35 | -15.02 +- 1.49 | 0/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 6.11 | -1.73 +- 0.26 | 0/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 40.87 | -11.88 +- 3.16 | 0/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKB 3.15 / 3.30
  sub-03: STACKc2 9.40 / 10.85   STACKB 2.55 / 4.05
  sub-05: STACKc2 5.35 / 6.65   STACKB 2.40 / 2.80
  sub-07: STACKc2 9.60 / 9.30   STACKB 2.65 / 3.10
