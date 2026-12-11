4 paired folds

| track | metric | STACKc2 | STACKk | diff | folds STACKk > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 8.74 | +0.59 +- 0.35 | 4/4 |
| zero | val single Top-5 | 24.52 | 26.12 | +1.60 +- 0.36 | 4/4 |
| zero | test single Top-1 (descr.) | 7.12 | 7.80 | +0.68 +- 0.09 | 4/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 44.75 | -2.50 +- 1.97 | 1/4 |
| cal300 | val single Top-1 | 9.04 | 9.94 | +0.90 +- 0.11 | 4/4 |
| cal300 | val single Top-5 | 27.37 | 29.29 | +1.91 +- 0.25 | 4/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 8.74 | +0.90 +- 0.09 | 4/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 52.00 | -0.75 +- 1.85 | 1/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKk 8.75 / 10.20
  sub-03: STACKc2 9.40 / 10.85   STACKk 9.45 / 11.55
  sub-05: STACKc2 5.35 / 6.65   STACKk 5.55 / 7.50
  sub-07: STACKc2 9.60 / 9.30   STACKk 11.20 / 10.50
