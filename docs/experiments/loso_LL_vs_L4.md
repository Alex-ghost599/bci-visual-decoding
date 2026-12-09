4 paired folds

| track | metric | L4 | LL | diff | folds LL > L4 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 3.77 | 5.74 | +1.96 +- 0.27 | 4/4 |
| zero | val single Top-5 | 13.37 | 17.47 | +4.10 +- 0.63 | 4/4 |
| zero | test single Top-1 (descr.) | 2.94 | 5.07 | +2.13 +- 0.44 | 4/4 |
| zero | test 80-avg Top-1 (descr.) | 8.50 | 16.25 | +7.75 +- 2.87 | 4/4 |
| cal300 | val single Top-1 | 5.12 | 6.87 | +1.75 +- 0.29 | 4/4 |
| cal300 | val single Top-5 | 16.47 | 22.37 | +5.90 +- 0.54 | 4/4 |
| cal300 | test single Top-1 (descr.) | 4.10 | 6.34 | +2.24 +- 0.54 | 4/4 |
| cal300 | test 80-avg Top-1 (descr.) | 15.37 | 27.37 | +12.00 +- 1.22 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: L4 4.45 / 5.75   LL 6.70 / 8.30
  sub-03: L4 3.80 / 5.70   LL 6.00 / 7.20
  sub-05: L4 2.85 / 4.20   LL 4.00 / 5.40
  sub-07: L4 4.00 / 4.85   LL 6.25 / 6.60
