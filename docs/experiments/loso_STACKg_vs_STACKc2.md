4 paired folds

| track | metric | STACKc2 | STACKg | diff | folds STACKg > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 8.26 | +0.11 +- 0.06 | 3/4 |
| zero | val single Top-5 | 24.52 | 24.45 | -0.07 +- 0.08 | 2/4 |
| zero | test single Top-1 (descr.) | 7.12 | 7.03 | -0.09 +- 0.08 | 1/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 46.62 | -0.63 +- 0.43 | 1/4 |
| cal300 | val single Top-1 | 9.04 | 9.49 | +0.45 +- 0.06 | 4/4 |
| cal300 | val single Top-5 | 27.37 | 27.85 | +0.47 +- 0.13 | 4/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 7.79 | -0.06 +- 0.15 | 1/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 51.00 | -1.75 +- 1.36 | 1/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKg 8.25 / 9.65
  sub-03: STACKc2 9.40 / 10.85   STACKg 9.45 / 11.45
  sub-05: STACKc2 5.35 / 6.65   STACKg 5.60 / 7.10
  sub-07: STACKc2 9.60 / 9.30   STACKg 9.75 / 9.75
