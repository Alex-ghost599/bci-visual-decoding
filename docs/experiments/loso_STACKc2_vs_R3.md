4 paired folds

| track | metric | R3 | STACKc2 | diff | folds STACKc2 > R3 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.11 | 8.15 | +2.04 +- 0.51 | 4/4 |
| zero | val single Top-5 | 19.75 | 24.52 | +4.77 +- 1.46 | 4/4 |
| zero | test single Top-1 (descr.) | 5.85 | 7.12 | +1.27 +- 0.47 | 4/4 |
| zero | test 80-avg Top-1 (descr.) | 21.00 | 47.25 | +26.25 +- 5.06 | 4/4 |
| cal300 | val single Top-1 | 8.65 | 9.04 | +0.39 +- 0.50 | 3/4 |
| cal300 | val single Top-5 | 24.89 | 27.37 | +2.49 +- 1.43 | 3/4 |
| cal300 | test single Top-1 (descr.) | 7.43 | 7.84 | +0.41 +- 0.68 | 2/4 |
| cal300 | test 80-avg Top-1 (descr.) | 32.75 | 52.75 | +20.00 +- 5.93 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: R3 6.65 / 8.65   STACKc2 8.25 / 9.35
  sub-03: R3 6.05 / 9.30   STACKc2 9.40 / 10.85
  sub-05: R3 4.40 / 6.50   STACKc2 5.35 / 6.65
  sub-07: R3 7.35 / 10.15   STACKc2 9.60 / 9.30
