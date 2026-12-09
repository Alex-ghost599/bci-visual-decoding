4 paired folds

| track | metric | L4 | R3 | diff | folds R3 > L4 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 3.77 | 6.11 | +2.34 +- 0.37 | 4/4 |
| zero | val single Top-5 | 13.37 | 19.75 | +6.37 +- 0.75 | 4/4 |
| zero | test single Top-1 (descr.) | 2.94 | 5.85 | +2.91 +- 0.37 | 4/4 |
| zero | test 80-avg Top-1 (descr.) | 8.50 | 21.00 | +12.50 +- 3.26 | 4/4 |
| cal300 | val single Top-1 | 5.12 | 8.65 | +3.52 +- 0.65 | 4/4 |
| cal300 | val single Top-5 | 16.47 | 24.89 | +8.41 +- 0.85 | 4/4 |
| cal300 | test single Top-1 (descr.) | 4.10 | 7.43 | +3.33 +- 0.49 | 4/4 |
| cal300 | test 80-avg Top-1 (descr.) | 15.37 | 32.75 | +17.37 +- 3.66 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: L4 4.45 / 5.75   R3 6.65 / 8.65
  sub-03: L4 3.80 / 5.70   R3 6.05 / 9.30
  sub-05: L4 2.85 / 4.20   R3 4.40 / 6.50
  sub-07: L4 4.00 / 4.85   R3 7.35 / 10.15
