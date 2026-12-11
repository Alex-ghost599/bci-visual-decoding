4 paired folds

| track | metric | STACKc2 | STACKsig02 | diff | folds STACKsig02 > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 8.04 | -0.11 +- 0.32 | 1/4 |
| zero | val single Top-5 | 24.52 | 24.02 | -0.50 +- 0.53 | 1/4 |
| zero | test single Top-1 (descr.) | 7.12 | 6.85 | -0.28 +- 0.21 | 1/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 48.12 | +0.87 +- 1.82 | 3/4 |
| cal300 | val single Top-1 | 9.04 | 9.22 | +0.19 +- 0.18 | 3/4 |
| cal300 | val single Top-5 | 27.37 | 26.71 | -0.66 +- 0.57 | 1/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 7.72 | -0.12 +- 0.30 | 1/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 53.12 | +0.37 +- 1.75 | 2/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKsig02 7.80 / 9.70
  sub-03: STACKc2 9.40 / 10.85   STACKsig02 8.70 / 10.65
  sub-05: STACKc2 5.35 / 6.65   STACKsig02 5.30 / 6.65
  sub-07: STACKc2 9.60 / 9.30   STACKsig02 10.35 / 9.90
