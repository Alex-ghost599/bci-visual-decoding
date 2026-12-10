4 paired folds

| track | metric | SA1rccal | E5P | diff | folds E5P > SA1rccal |
|---|---|---|---|---|---|
| zero | val single Top-1 | 7.16 | 7.11 | -0.05 +- 0.17 | 2/4 |
| zero | val single Top-5 | 22.29 | 21.96 | -0.33 +- 0.28 | 2/4 |
| zero | test single Top-1 (descr.) | 6.34 | 6.29 | -0.06 +- 0.17 | 2/4 |
| zero | test 80-avg Top-1 (descr.) | 36.12 | 34.75 | -1.38 +- 2.56 | 2/4 |
| cal300 | val single Top-1 | 7.82 | 7.22 | -0.60 +- 0.71 | 2/4 |
| cal300 | val single Top-5 | 24.75 | 22.09 | -2.66 +- 1.40 | 1/4 |
| cal300 | test single Top-1 (descr.) | 7.11 | 6.42 | -0.69 +- 0.60 | 2/4 |
| cal300 | test 80-avg Top-1 (descr.) | 36.37 | 36.25 | -0.12 +- 1.34 | 2/4 |

per fold (val single Top-1, zero / cal300):
  sub-01: SA1rccal 6.80 / 8.30   E5P 7.10 / 7.00
  sub-03: SA1rccal 7.90 / 10.05   E5P 7.70 / 7.80
  sub-05: SA1rccal 4.75 / 4.70   E5P 4.90 / 5.00
  sub-07: SA1rccal 9.20 / 8.25   E5P 8.75 / 9.10
