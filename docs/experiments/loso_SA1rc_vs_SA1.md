4 paired folds

| track | metric | SA1 | SA1rc | diff | folds SA1rc > SA1 |
|---|---|---|---|---|---|
| zero | val single Top-1 | 6.60 | 7.35 | +0.75 +- 0.30 | 4/4 |
| zero | val single Top-5 | 20.49 | 22.41 | +1.93 +- 0.66 | 4/4 |
| zero | test single Top-1 (descr.) | 5.56 | 6.32 | +0.77 +- 0.42 | 3/4 |
| zero | test 80-avg Top-1 (descr.) | 31.12 | 36.87 | +5.75 +- 1.74 | 4/4 |
| cal300 | val single Top-1 | 6.60 | 7.35 | +0.75 +- 0.30 | 4/4 |
| cal300 | val single Top-5 | 20.49 | 22.41 | +1.93 +- 0.66 | 4/4 |
| cal300 | test single Top-1 (descr.) | 5.56 | 6.32 | +0.77 +- 0.42 | 3/4 |
| cal300 | test 80-avg Top-1 (descr.) | 31.12 | 36.87 | +5.75 +- 1.74 | 4/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: SA1 6.65 / 6.65   SA1rc 7.10 / 7.10
  sub-03: SA1 7.00 / 7.00   SA1rc 8.25 / 8.25
  sub-05: SA1 4.65 / 4.65   SA1rc 4.70 / 4.70
  sub-07: SA1 8.10 / 8.10   SA1rc 9.35 / 9.35
