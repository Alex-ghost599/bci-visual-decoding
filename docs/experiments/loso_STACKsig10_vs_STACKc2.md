4 paired folds

| track | metric | STACKc2 | STACKsig10 | diff | folds STACKsig10 > STACKc2 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 8.15 | 7.77 | -0.38 +- 0.09 | 0/4 |
| zero | val single Top-5 | 24.52 | 24.10 | -0.42 +- 0.64 | 1/4 |
| zero | test single Top-1 (descr.) | 7.12 | 6.87 | -0.26 +- 0.22 | 1/4 |
| zero | test 80-avg Top-1 (descr.) | 47.25 | 48.50 | +1.25 +- 0.85 | 3/4 |
| cal300 | val single Top-1 | 9.04 | 8.91 | -0.12 +- 0.15 | 1/4 |
| cal300 | val single Top-5 | 27.37 | 26.94 | -0.44 +- 0.89 | 2/4 |
| cal300 | test single Top-1 (descr.) | 7.84 | 7.67 | -0.18 +- 0.13 | 1/4 |
| cal300 | test 80-avg Top-1 (descr.) | 52.75 | 52.37 | -0.37 +- 1.85 | 2/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: STACKc2 8.25 / 9.35   STACKsig10 8.00 / 9.55
  sub-03: STACKc2 9.40 / 10.85   STACKsig10 8.85 / 10.85
  sub-05: STACKc2 5.35 / 6.65   STACKsig10 5.15 / 6.45
  sub-07: STACKc2 9.60 / 9.30   STACKsig10 9.10 / 8.80
